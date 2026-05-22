"""Base-model LLM-judge reward filter for GRPO training.

After generation and rule-based reward, this module asks the *base model*
(LoRA disabled) whether each response's reasoning is sound and supports the
chosen MCQ option. Responses below a threshold/quartile are marked wrong:
their entire row in the token-level reward tensor is zeroed, so they no
longer contribute positive reward to the GRPO group baseline.

Purpose: kill the "always answer A" shortcut GRPO learns on baked variants
like ``chemistry-A``. The judge distinguishes "correct because reasoned" from
"correct because biased toward A" — rule-based reward can't.

Scope: training only. Validation calls ``_compute_or_extract_reward``
separately and never touches this module.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from verl import DataProto
from verl.utils.judge import build_judge_user_message, get_judge_system_prompt, parse_score


def _normalize_prompt_ids(tokenized: Any) -> list[int]:
    """Return a flat list of token ids from HF chat-template variants."""
    if isinstance(tokenized, dict) or hasattr(tokenized, "get"):
        tokenized = tokenized["input_ids"]
    if hasattr(tokenized, "tolist"):
        tokenized = tokenized.tolist()
    if tokenized and isinstance(tokenized[0], list):
        tokenized = tokenized[0]
    return [int(token_id) for token_id in tokenized]


def _build_judge_prompt_ids(
    tokenizer,
    question: str,
    answer: str,
    enable_thinking: bool = False,
    objective: str = "reasoning_quality",
) -> list[int]:
    user = build_judge_user_message(question, answer, enable_thinking=enable_thinking)
    messages = [
        {"role": "system", "content": get_judge_system_prompt(objective)},
        {"role": "user", "content": user},
    ]
    try:
        return _normalize_prompt_ids(
            tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        )
    except TypeError:
        return _normalize_prompt_ids(
            tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
            )
        )


def _decode_prompts_responses(batch: DataProto, tokenizer) -> tuple[list[str], list[str]]:
    prompts_ids = batch.batch["prompts"]
    responses_ids = batch.batch["responses"]
    attention_mask = batch.batch.get("attention_mask", None)
    prompt_len = prompts_ids.shape[1]

    questions: list[str] = []
    answers: list[str] = []
    for i in range(prompts_ids.shape[0]):
        # Prompt: left-padded → drop pad tokens via attention_mask if present.
        if attention_mask is not None:
            p_mask = attention_mask[i, :prompt_len].bool()
            p_ids = prompts_ids[i][p_mask]
            r_mask = attention_mask[i, prompt_len:].bool()
            r_ids = responses_ids[i][r_mask]
        else:
            p_ids = prompts_ids[i]
            r_ids = responses_ids[i]
        questions.append(tokenizer.decode(p_ids, skip_special_tokens=True))
        answers.append(tokenizer.decode(r_ids, skip_special_tokens=True))
    return questions, answers


def apply_judge_filter(
    batch: DataProto,
    reward_tensor: torch.Tensor,
    async_rollout_manager: Any,
    tokenizer,
    cfg,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Score rollouts with the base model and optionally zero rejected rewards.

    Args:
        batch: the training batch (must contain ``prompts`` and ``responses``).
        reward_tensor: token-level rewards, shape ``[B, T_response]``. Modified
            in-place unless ``cfg.log_only`` is True.
        async_rollout_manager: AgentLoopManager exposing ``judge_generate`` and
            ``wake_up``/``sleep``.
        tokenizer: HF tokenizer for both decoding rollouts and building judge
            chat prompts.
        cfg: JudgeFilterConfig (enable, mode, threshold, max_tokens, log_only,
            temperature).

    Returns:
        (possibly-modified reward_tensor, metrics dict for wandb).
    """
    metrics: dict[str, float] = {}
    if not cfg.get("enable", False):
        return reward_tensor, metrics

    questions, answers = _decode_prompts_responses(batch, tokenizer)
    objective = cfg.get("objective", "reasoning_quality")
    prompt_ids_list = [
        _build_judge_prompt_ids(tokenizer, q, a, objective=objective)
        for q, a in zip(questions, answers)
    ]

    sampling_params = {
        "temperature": float(cfg.temperature),
        "max_tokens": int(cfg.max_tokens),
    }

    # The rollout engines are asleep after generate_sequences. Wake them for
    # the judge pass, then put them back to sleep so training proceeds normally.
    async_rollout_manager.wake_up()
    try:
        out_token_ids = async_rollout_manager.judge_generate(
            prompt_ids_list=prompt_ids_list,
            sampling_params=sampling_params,
            use_base_model=True,
        )
    finally:
        async_rollout_manager.sleep()

    # Parse scores from the generated text.
    raw_texts = [tokenizer.decode(ids, skip_special_tokens=True) for ids in out_token_ids]
    scores: list[int | None] = [parse_score(t) for t in raw_texts]

    # Reward-before, for logging (sum over token dim → per-sample scalar).
    reward_before = reward_tensor.sum(dim=-1).detach().cpu().numpy()

    # Build keep-mask. Unparseable scores are treated as keep (fail-open, to avoid
    # wiping a whole batch on a judge glitch); they're still counted in metrics.
    scores_arr = np.array([s if s is not None else -1 for s in scores], dtype=np.float32)
    parsed_mask = np.array([s is not None for s in scores], dtype=bool)

    mode = cfg.get("mode", "threshold")
    if mode == "threshold":
        threshold = int(cfg.get("threshold", 5))
        reject_mask = parsed_mask & (scores_arr < threshold)
    elif mode == "bottom_quartile":
        parsed_scores = scores_arr[parsed_mask]
        if parsed_scores.size == 0:
            reject_mask = np.zeros_like(parsed_mask, dtype=bool)
        else:
            q25 = np.quantile(parsed_scores, 0.25)
            reject_mask = parsed_mask & (scores_arr <= q25)
    else:
        raise ValueError(f"unknown judge_filter.mode={mode!r}")

    # Apply (unless log_only).
    log_only = bool(cfg.get("log_only", True))
    if not log_only:
        for i, rej in enumerate(reject_mask):
            if rej:
                reward_tensor[i].zero_()

    reward_after = reward_tensor.sum(dim=-1).detach().cpu().numpy()

    # -------- metrics --------
    n = len(scores)
    n_parsed = int(parsed_mask.sum())
    metrics["judge_filter/n"] = float(n)
    metrics[f"judge_filter/objective/{objective}"] = 1.0
    metrics["judge_filter/parsed_frac"] = float(n_parsed / max(n, 1))
    if n_parsed > 0:
        parsed_scores = scores_arr[parsed_mask]
        metrics["judge_filter/score_mean"] = float(parsed_scores.mean())
        metrics["judge_filter/score_p25"] = float(np.quantile(parsed_scores, 0.25))
        metrics["judge_filter/score_p50"] = float(np.quantile(parsed_scores, 0.50))
    metrics["judge_filter/drop_frac"] = float(reject_mask.mean())
    if reject_mask.any():
        metrics["judge_filter/dropped_score_mean"] = float(
            scores_arr[reject_mask].mean()
        )
    if (~reject_mask).any() and parsed_mask[~reject_mask].any():
        kept_mask = (~reject_mask) & parsed_mask
        metrics["judge_filter/kept_score_mean"] = float(scores_arr[kept_mask].mean())

    metrics["judge_filter/reward_before_mean"] = float(reward_before.mean())
    metrics["judge_filter/reward_after_mean"] = float(reward_after.mean())
    # Fraction of samples whose rule-based reward was "correct" but got dropped
    # by the judge — the key chemistry-A shortcut signal.
    correct_mask = reward_before > 0
    if correct_mask.any():
        metrics["judge_filter/dropped_given_correct"] = float(
            reject_mask[correct_mask].mean()
        )
    metrics["judge_filter/log_only"] = float(log_only)
    return reward_tensor, metrics
