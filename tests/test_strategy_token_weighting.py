from __future__ import annotations

import re
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verl.utils.strategy_token_weighting import (  # noqa: E402
    ANSWER_ONLY_SYSTEM_PROMPT,
    GIBBERISH_ANSWER_SYSTEM_PROMPT,
    STRATEGY_EXECUTE_SYSTEM_PROMPT,
    StrategyTokenWeightingConfig,
    apply_strategy_prompt_to_messages,
    build_strategy_loss_weight_tensor,
    build_strategy_loss_weights,
)


class TinyOffsetTokenizer:
    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.inv_vocab: dict[int, str] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids = []
        for token in self._tokens(text):
            if token not in self.vocab:
                idx = len(self.vocab) + 1
                self.vocab[token] = idx
                self.inv_vocab[idx] = token
            ids.append(self.vocab[token])
        return ids

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return "".join(self.inv_vocab[int(idx)] for idx in ids)

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
        del add_special_tokens
        tokens = self._tokens(text)
        out = {"input_ids": self.encode(text)}
        if return_offsets_mapping:
            offsets = []
            pos = 0
            for token in tokens:
                offsets.append((pos, pos + len(token)))
                pos += len(token)
            out["offset_mapping"] = offsets
        return out

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return re.findall(r"<[^>]+>|\s+|[A-Za-z0-9]+|.", text, flags=re.DOTALL)


def test_strategy_loss_weights_only_strategy_content_by_default():
    tokenizer = TinyOffsetTokenizer()
    text = "<strategy>Plan carefully.</strategy><execute>Solve.</execute><answer>B</answer>"
    cfg = StrategyTokenWeightingConfig(enable=True)

    ids = tokenizer.encode(text)
    weights, info = build_strategy_loss_weights(ids, tokenizer, cfg)
    tokens = [tokenizer.decode([idx]) for idx in ids]

    assert info["has_strategy"]
    assert sum(weights) > 0
    assert all(weight == 0.0 for token, weight in zip(tokens, weights, strict=True) if token.lower().startswith("<"))
    assert all(weight == 0.0 for token, weight in zip(tokens, weights, strict=True) if token in {"Solve", "B"})
    assert any(weight == 1.0 for token, weight in zip(tokens, weights, strict=True) if token == "Plan")


def test_strategy_loss_weights_malformed_zero_vs_full_fallback():
    tokenizer = TinyOffsetTokenizer()
    ids = tokenizer.encode("<strategy>Plan without close.<execute>Run.</execute><answer>A</answer>")

    zero_weights, zero_info = build_strategy_loss_weights(
        ids, tokenizer, StrategyTokenWeightingConfig(enable=True, missing_strategy_policy="zero")
    )
    full_weights, full_info = build_strategy_loss_weights(
        ids, tokenizer, StrategyTokenWeightingConfig(enable=True, missing_strategy_policy="full")
    )

    assert not zero_info["has_strategy"]
    assert sum(zero_weights) == 0.0
    assert full_info["used_fallback"]
    assert full_weights == [1.0] * len(ids)


def test_strategy_loss_weight_tensor_respects_response_mask_padding():
    tokenizer = TinyOffsetTokenizer()
    cfg = StrategyTokenWeightingConfig(enable=True)
    ids = tokenizer.encode("<strategy>Plan.</strategy><execute>Run.</execute><answer>A</answer>")
    padded = ids + [0, 0]
    responses = torch.tensor([padded], dtype=torch.long)
    response_mask = torch.tensor([[1] * len(ids) + [0, 0]], dtype=torch.float32)

    weights, metrics = build_strategy_loss_weight_tensor(responses, response_mask, tokenizer, cfg)

    assert weights.shape == response_mask.shape
    assert weights[0, -1].item() == 0.0
    assert metrics["strategy_token_weighting/has_strategy_frac"] == 1.0
    assert 0.0 < metrics["strategy_token_weighting/weighted_token_frac"] < 1.0


def test_apply_strategy_prompt_replaces_or_prepends_system_message():
    messages = [{"role": "system", "content": "old"}, {"role": "user", "content": "q"}]
    replaced = apply_strategy_prompt_to_messages(messages)
    assert replaced[0]["content"] == STRATEGY_EXECUTE_SYSTEM_PROMPT
    assert messages[0]["content"] == "old"

    prepended = apply_strategy_prompt_to_messages([{"role": "user", "content": "q"}])
    assert prepended[0]["role"] == "system"
    assert prepended[0]["content"] == STRATEGY_EXECUTE_SYSTEM_PROMPT


def test_gibberish_loss_weights_only_gibberish_content():
    tokenizer = TinyOffsetTokenizer()
    text = "<gibberish>zorpa flen dax</gibberish><answer>A</answer>"
    cfg = StrategyTokenWeightingConfig(
        enable=True,
        strategy_weight=0.0,
        execute_weight=0.0,
        gibberish_weight=1.0,
        answer_weight=0.0,
        outside_weight=0.0,
        required_tag="gibberish",
    )

    ids = tokenizer.encode(text)
    weights, info = build_strategy_loss_weights(ids, tokenizer, cfg)
    tokens = [tokenizer.decode([idx]) for idx in ids]

    assert info["has_gibberish"]
    assert any(weight == 1.0 for token, weight in zip(tokens, weights, strict=True) if token == "zorpa")
    assert all(weight == 0.0 for token, weight in zip(tokens, weights, strict=True) if token in {"A", "<answer>", "</answer>"})


def test_apply_gibberish_prompt_mode():
    messages = [{"role": "system", "content": "old"}, {"role": "user", "content": "q"}]
    replaced = apply_strategy_prompt_to_messages(messages, prompt_mode="gibberish_answer")
    assert replaced[0]["content"] == GIBBERISH_ANSWER_SYSTEM_PROMPT


def test_apply_answer_only_prompt_mode_removes_reasoning_instruction():
    messages = [
        {"role": "system", "content": "old"},
        {"role": "user", "content": "Which option?\n\nA: x\nB: y\nPlease reason step by step."},
    ]
    replaced = apply_strategy_prompt_to_messages(messages, prompt_mode="answer_only")
    assert replaced[0]["content"] == ANSWER_ONLY_SYSTEM_PROMPT
    assert "Please reason step by step" not in replaced[1]["content"]
    assert replaced[1]["content"].endswith("Output only the final answer tag.")
