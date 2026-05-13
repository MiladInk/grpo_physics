"""Verify the SFT dataset produced by data/sft/generate_sft_sciknoweval.py
matches the GRPO eval prompt formatting, so training-time and inference-time
token sequences line up.

What is checked
    * The tokens seen at SFT time *before the assistant response* equal the
      tokens the GRPO eval path feeds the model as prompt (system+user, via
      tokenizer.apply_chat_template(..., add_generation_prompt=True)). This is
      the key invariant: if it ever breaks, the SFT-tuned model will see a
      different prefix at eval than at training.
    * The assistant response is actually included in the SFT sequence (it
      appears verbatim inside the tokens covered by loss_mask=1).
    * The response-parser used to choose correct rows is well-behaved: the
      format regex matches the sampled response pattern, and extract_xml_answer
      on the same text returns the expected letter.

The test loads the real Qwen3-8B tokenizer from HF cache. If it cannot be
loaded offline (no cache), we skip rather than hit the network.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from data.sft.generate_sft_sciknoweval import (
    allocate_sample_counts,
    build_chat_messages,
    classify_response,
)
from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset
from verl.utils.reward_score.feedback.mcq import extract_xml_answer, is_correct_format

MODEL = "Qwen/Qwen3-8B"


@pytest.fixture(scope="module")
def tokenizer():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    except Exception as exc:
        pytest.skip(f"Qwen3-8B tokenizer unavailable offline: {exc}")


SYSTEM = (
    "\nGiven a question and four options, please select the right answer. "
    "Respond in the following format:\n<reasoning>\n...\n</reasoning>\n<answer>\n...\n</answer>\n"
)
USER = (
    "Which process converts light energy into chemical energy in plants?\n\n"
    "A: photosynthesis\nB: osmosis\nC: digestion\nD: cancer\n"
    "Please reason step by step."
)
ASSISTANT = (
    "<reasoning>\nPlants use chlorophyll to convert light into chemical energy "
    "during photosynthesis.\n</reasoning>\n<answer>\nA\n</answer>"
)


def _sft_row_parquet(tmp_path: Path) -> Path:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER},
        {"role": "assistant", "content": ASSISTANT},
    ]
    df = pd.DataFrame([{"messages": messages}])
    p = tmp_path / "train.parquet"
    df.to_parquet(p, index=False)
    return p


def _grpo_eval_prompt_token_ids(tokenizer) -> list[int]:
    """Exactly what the RL/eval rollout path tokenizes: system + user with
    add_generation_prompt=True. See verl/utils/dataset/rl_dataset.py:247.
    """
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER},
    ]
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, enable_thinking=False
    )


def _build_dataset(tokenizer, parquet_path: Path) -> MultiTurnSFTDataset:
    cfg = OmegaConf.create(
        {
            "messages_key": "messages",
            "pad_mode": "no_padding",
            "truncation": "error",
            "max_length": 8192,
            "apply_chat_template_kwargs": {"enable_thinking": False},
            "ignore_input_ids_mismatch": True,
        }
    )
    return MultiTurnSFTDataset(str(parquet_path), tokenizer, cfg)


def test_sft_prompt_prefix_matches_grpo_eval(tokenizer, tmp_path):
    """The non-loss prefix at SFT training time must exactly equal the tokens
    GRPO eval sends the model as the prompt."""
    ds = _build_dataset(tokenizer, _sft_row_parquet(tmp_path))
    item = ds[0]
    input_ids = item["input_ids"].tolist()
    loss_mask = item["loss_mask"].tolist()
    # pad_mode=no_padding so no trimming needed; sequence length == tokens kept.

    # Prefix = all contiguous tokens with loss_mask == 0 at the start of the
    # sequence (i.e., up to where the assistant's content starts being trained).
    prefix_len = 0
    for m in loss_mask:
        if m == 0:
            prefix_len += 1
        else:
            break
    sft_prefix = input_ids[:prefix_len]

    eval_prompt = _grpo_eval_prompt_token_ids(tokenizer)

    assert sft_prefix == eval_prompt, (
        "SFT prompt prefix diverges from GRPO eval prompt.\n"
        f"sft_prefix (len={len(sft_prefix)}): {sft_prefix[:40]}...\n"
        f"eval_prompt (len={len(eval_prompt)}): {eval_prompt[:40]}...\n"
        f"sft decoded: {tokenizer.decode(sft_prefix)!r}\n"
        f"eval decoded: {tokenizer.decode(eval_prompt)!r}"
    )


def test_sft_response_is_present_in_loss_region(tokenizer, tmp_path):
    """The assistant response must appear verbatim inside the loss-masked
    portion of the sequence."""
    ds = _build_dataset(tokenizer, _sft_row_parquet(tmp_path))
    item = ds[0]
    input_ids = item["input_ids"]
    loss_mask = item["loss_mask"]

    loss_tokens = input_ids[loss_mask.bool()].tolist()
    decoded = tokenizer.decode(loss_tokens)
    assert "<answer>" in decoded and "A" in decoded, decoded
    # The reasoning block and final answer letter must both be represented
    # somewhere in the trained-on tokens.
    assert "chlorophyll" in decoded or "Plants" in decoded, decoded


def test_answer_parser_matches_generator(tokenizer):
    """The parser used to decide correctness is the one the RL reward fn uses.
    Sanity-check format check + letter extraction on the fixture response."""
    assert is_correct_format(ASSISTANT)
    assert extract_xml_answer(ASSISTANT) == "A"

    malformed = "The answer is A."
    assert not is_correct_format(malformed)

    wrong_letter_but_format_ok = "<reasoning>x</reasoning>\n<answer>\nB\n</answer>"
    assert is_correct_format(wrong_letter_but_format_ok)
    assert extract_xml_answer(wrong_letter_but_format_ok) == "B"


def test_chat_template_dict_roundtrip(tmp_path, tokenizer):
    """Smoke check: pandas/pyarrow can losslessly round-trip the messages
    column used by MultiTurnSFTDataset."""
    p = _sft_row_parquet(tmp_path)
    df = pd.read_parquet(p)
    msgs = df.iloc[0]["messages"]
    # pyarrow returns ndarray of dicts — normalize.
    msgs = [dict(m) for m in msgs]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert msgs[2]["content"] == ASSISTANT


def test_exact_rollout_budget_allocator_distributes_remainder():
    counts = allocate_sample_counts(num_questions=1890, n=8, target_rollouts=512000, seed=0)
    assert sum(counts) == 512000
    assert set(counts) == {270, 271}
    assert counts.count(271) == 1700
    assert counts.count(270) == 190


def test_answer_only_sft_prompt_mode_rewrites_system_and_user():
    messages = build_chat_messages(
        {"system": SYSTEM, "prompt": USER},
        prompt_mode="answer_only",
    )
    assert "Do not write reasoning" in messages[0]["content"]
    assert messages[1]["content"].endswith("Output only the final answer tag.")
    assert "Please reason step by step" not in messages[1]["content"]


def test_strict_answer_only_classifier_distinguishes_tail_answer_from_whole_response():
    answer_correct, correct_format, strict_answer_only, pred = classify_response(
        "Some text first.\n<answer>A</answer>",
        "A",
    )
    assert answer_correct
    assert correct_format
    assert not strict_answer_only
    assert pred == "A"

    answer_correct, correct_format, strict_answer_only, pred = classify_response("<answer>A</answer>", "A")
    assert answer_correct
    assert correct_format
    assert strict_answer_only
    assert pred == "A"
