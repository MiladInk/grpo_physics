"""Utilities for tagged MCQ prompting and response-token loss weights."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import torch


DEFAULT_MCQ_SYSTEM_PROMPT = (
    "\nGiven a question and four options, please select the right answer. "
    "Respond in the following format:\n<reasoning>\n...\n</reasoning>\n<answer>\n...\n</answer>\n\n"
    "For the answer, only output the letter corresponding to the correct option (A, B, C, or D), "
    "and nothing else. Do not restate the answer text. For example, if the answer is \"A\", just output:\n"
    "<answer>\nA\n</answer>\n"
)

STRATEGY_EXECUTE_SYSTEM_PROMPT = (
    "\nGiven a question and four options, please select the right answer. "
    "First write a plan for how to solve the question inside <strategy> and </strategy> tags. "
    "Then execute that plan inside <execute> and </execute> tags. "
    "Finally provide the selected option inside <answer> and </answer> tags.\n\n"
    "Respond in the following format:\n"
    "<strategy>\n...\n</strategy>\n"
    "<execute>\n...\n</execute>\n"
    "<answer>\n...\n</answer>\n\n"
    "For the answer, only output the letter corresponding to the correct option (A, B, C, or D), "
    "and nothing else. Do not restate the answer text. For example, if the answer is \"A\", just output:\n"
    "<answer>\nA\n</answer>\n"
)

GIBBERISH_ANSWER_SYSTEM_PROMPT = (
    "\nGiven a question and four options, please select the right answer. "
    "First write arbitrary gibberish inside <gibberish> and </gibberish> tags. "
    "The gibberish may be random-looking nonsense and does not need to explain your answer. "
    "Then provide the selected option inside <answer> and </answer> tags.\n\n"
    "Respond in the following format:\n"
    "<gibberish>\n...\n</gibberish>\n"
    "<answer>\n...\n</answer>\n\n"
    "For the answer, only output the letter corresponding to the correct option (A, B, C, or D), "
    "and nothing else. Do not restate the answer text. For example, if the answer is \"A\", just output:\n"
    "<answer>\nA\n</answer>\n"
)

ANSWER_ONLY_SYSTEM_PROMPT = (
    "\nGiven a question and four options, please select the right answer. "
    "Do not write reasoning or any other text. Respond with only one XML answer tag "
    "containing the letter corresponding to the correct option.\n\n"
    "The entire response must have exactly this form:\n"
    "<answer>A</answer>\n\n"
    "Replace A with the correct option letter (A, B, C, or D). Do not restate the answer text."
)

SECTION_TAGS = ("strategy", "execute", "gibberish", "answer")
PROMPT_MODES = {
    "strategy_execute": STRATEGY_EXECUTE_SYSTEM_PROMPT,
    "gibberish_answer": GIBBERISH_ANSWER_SYSTEM_PROMPT,
    "answer_only": ANSWER_ONLY_SYSTEM_PROMPT,
}


@dataclass(frozen=True)
class StrategyTokenWeightingConfig:
    enable: bool = False
    strategy_weight: float = 1.0
    execute_weight: float = 0.0
    gibberish_weight: float = 0.0
    answer_weight: float = 0.0
    outside_weight: float = 0.0
    include_tags: bool = False
    missing_strategy_policy: str = "zero"
    required_tag: str = "strategy"

    @classmethod
    def from_config(cls, cfg: Any) -> "StrategyTokenWeightingConfig":
        if cfg is None:
            return cls()
        return cls(
            enable=bool(cfg.get("enable", False)),
            strategy_weight=float(cfg.get("strategy_weight", 1.0)),
            execute_weight=float(cfg.get("execute_weight", 0.0)),
            gibberish_weight=float(cfg.get("gibberish_weight", 0.0)),
            answer_weight=float(cfg.get("answer_weight", 0.0)),
            outside_weight=float(cfg.get("outside_weight", 0.0)),
            include_tags=bool(cfg.get("include_tags", False)),
            missing_strategy_policy=str(cfg.get("missing_strategy_policy", "zero")),
            required_tag=str(cfg.get("required_tag", "strategy")),
        )


def apply_strategy_prompt_to_messages(messages: Any, prompt_mode: str = "strategy_execute") -> Any:
    """Return a copy of chat messages with the MCQ system prompt replaced."""
    system_prompt = PROMPT_MODES.get(prompt_mode)
    if system_prompt is None:
        raise ValueError(f"Unsupported strategy prompt mode: {prompt_mode!r}")
    if messages is None:
        return messages
    out = [dict(message) for message in list(messages)]
    for message in out:
        if message.get("role") == "system":
            message["content"] = system_prompt
            break
    else:
        out = [{"role": "system", "content": system_prompt}] + out

    if prompt_mode == "answer_only":
        for message in out:
            if message.get("role") == "user" and isinstance(message.get("content"), str):
                message["content"] = re.sub(
                    r"\n?Please reason step by step\.?\s*$",
                    "\nOutput only the final answer tag.",
                    message["content"],
                    flags=re.IGNORECASE,
                )
    return out


def _section_pattern(name: str) -> re.Pattern[str]:
    return re.compile(rf"<{name}>\s*(.*?)\s*</{name}>", re.IGNORECASE | re.DOTALL)


def find_section_spans(text: str, include_tags: bool = False) -> dict[str, list[tuple[int, int]]]:
    spans: dict[str, list[tuple[int, int]]] = {name: [] for name in SECTION_TAGS}
    for name in SECTION_TAGS:
        for match in _section_pattern(name).finditer(text):
            if include_tags:
                spans[name].append((match.start(), match.end()))
            else:
                spans[name].append((match.start(1), match.end(1)))
    return spans


def _overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < span_end and end > span_start for span_start, span_end in spans)


def _token_offsets_from_retokenization(text: str, tokenizer: Any, token_count: int) -> list[tuple[int, int]] | None:
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = list(encoded["offset_mapping"])
    if len(offsets) != token_count:
        return None
    return [(int(start), int(end)) for start, end in offsets]


def _token_offsets_from_prefix_decoding(token_ids: list[int], tokenizer: Any) -> list[tuple[int, int]]:
    offsets: list[tuple[int, int]] = []
    prev_end = 0
    for i in range(len(token_ids)):
        prefix = tokenizer.decode(token_ids[: i + 1], skip_special_tokens=True)
        end = len(prefix)
        offsets.append((prev_end, end))
        prev_end = end
    return offsets


def build_strategy_loss_weights(
    token_ids: list[int],
    tokenizer: Any,
    cfg: StrategyTokenWeightingConfig,
) -> tuple[list[float], dict[str, Any]]:
    """Build per-response-token weights from decoded strategy/execute/answer spans."""
    text = tokenizer.decode(token_ids, skip_special_tokens=True)
    spans = find_section_spans(text, include_tags=cfg.include_tags)
    has_sections = {name: bool(spans[name]) for name in SECTION_TAGS}
    required_tag = cfg.required_tag
    if required_tag not in SECTION_TAGS:
        raise ValueError(f"Unsupported required_tag={required_tag!r}; expected one of {SECTION_TAGS}")

    if not has_sections[required_tag] and cfg.missing_strategy_policy == "full":
        return [1.0] * len(token_ids), {
            **{f"has_{name}": has_sections[name] for name in SECTION_TAGS},
            "used_fallback": True,
            "decoded_text": text,
        }

    offsets = _token_offsets_from_retokenization(text, tokenizer, len(token_ids))
    offset_method = "retokenize"
    if offsets is None:
        offsets = _token_offsets_from_prefix_decoding(token_ids, tokenizer)
        offset_method = "prefix_decode"

    weights: list[float] = []
    for start, end in offsets:
        if end <= start:
            weights.append(0.0)
        elif _overlaps(start, end, spans["strategy"]):
            weights.append(cfg.strategy_weight)
        elif _overlaps(start, end, spans["execute"]):
            weights.append(cfg.execute_weight)
        elif _overlaps(start, end, spans["gibberish"]):
            weights.append(cfg.gibberish_weight)
        elif _overlaps(start, end, spans["answer"]):
            weights.append(cfg.answer_weight)
        else:
            weights.append(cfg.outside_weight)

    return weights, {
        **{f"has_{name}": has_sections[name] for name in SECTION_TAGS},
        "used_fallback": False,
        "offset_method": offset_method,
        "decoded_text": text,
    }


def build_strategy_loss_weight_tensor(
    responses: torch.Tensor,
    response_mask: torch.Tensor,
    tokenizer: Any,
    cfg: StrategyTokenWeightingConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Build a tensor aligned with `responses`/`response_mask` for actor loss weighting."""
    weights = torch.zeros_like(response_mask, dtype=torch.float32)
    total = int(response_mask.shape[0])
    has_section_counts = {name: 0 for name in SECTION_TAGS}
    fallback = 0
    weighted_tokens = 0.0

    for row_i in range(total):
        valid_len = int(response_mask[row_i].sum().item())
        token_ids = responses[row_i, :valid_len].detach().cpu().tolist()
        row_weights, info = build_strategy_loss_weights(token_ids, tokenizer, cfg)
        if row_weights:
            weights[row_i, :valid_len] = torch.tensor(row_weights, dtype=torch.float32, device=weights.device)
        for name in SECTION_TAGS:
            has_section_counts[name] += int(info[f"has_{name}"])
        fallback += int(info["used_fallback"])
        weighted_tokens += float(sum(row_weights))

    valid_tokens = float(response_mask.sum().item())
    return weights * response_mask.to(dtype=torch.float32), {
        **{
            f"strategy_token_weighting/has_{name}_frac": has_section_counts[name] / max(total, 1)
            for name in SECTION_TAGS
        },
        "strategy_token_weighting/fallback_frac": fallback / max(total, 1),
        "strategy_token_weighting/weighted_token_frac": weighted_tokens / max(valid_tokens, 1.0),
    }
