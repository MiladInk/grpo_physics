#!/usr/bin/env python3
"""Self-contained checks for strategy/execute/answer token loss weighting.

The script uses a tiny tokenizer with encode/decode/offset APIs so the tests are
fast and deterministic, and can optionally be rerun with a Hugging Face
tokenizer:

    python scripts/test_strategy_token_weighting.py
    python scripts/test_strategy_token_weighting.py --hf-tokenizer Qwen/Qwen3-8B
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verl.utils.strategy_token_weighting import StrategyTokenWeightingConfig, build_strategy_loss_weights


class TinyOffsetTokenizer:
    """A deterministic tokenizer that preserves offsets for tag-heavy strings."""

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

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return "".join(self.inv_vocab[int(idx)] for idx in ids)

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
        del add_special_tokens
        tokens = self._tokens(text)
        ids = self.encode(text)
        out = {"input_ids": ids}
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


def expected_labels(text: str, tokenizer, cfg: StrategyTokenWeightingConfig) -> str:
    ids = tokenizer.encode(text, add_special_tokens=False)
    weights, _ = build_strategy_loss_weights(ids, tokenizer, cfg)
    chars = []
    decoded = tokenizer.decode(ids, skip_special_tokens=True)
    offsets = tokenizer(decoded, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    for (start, end), weight in zip(offsets, weights, strict=True):
        piece = decoded[start:end]
        if not piece:
            continue
        marker = "S" if weight == cfg.strategy_weight else "E" if weight == cfg.execute_weight else "A" if weight == cfg.answer_weight else "."
        chars.append(marker * len(piece))
    return "".join(chars)


def run_case(name: str, text: str, tokenizer, cfg: StrategyTokenWeightingConfig, must_have: dict[str, bool]) -> None:
    ids = tokenizer.encode(text, add_special_tokens=False)
    weights, info = build_strategy_loss_weights(ids, tokenizer, cfg)
    assert len(weights) == len(ids), f"{name}: weight/token length mismatch"
    for key, expected in must_have.items():
        assert info[key] is expected, f"{name}: expected {key}={expected}, got {info[key]}"
    assert all(weight >= 0 for weight in weights), f"{name}: negative weight"
    if info["has_strategy"] and "<strategy>   </strategy>" not in text.lower():
        assert any(weight == cfg.strategy_weight for weight in weights), f"{name}: no weighted strategy tokens"
    print(f"[ok] {name}: tokens={len(ids)} labels={expected_labels(text, tokenizer, cfg)}")


def run_all(tokenizer) -> None:
    cfg = StrategyTokenWeightingConfig(
        enable=True,
        strategy_weight=1.0,
        execute_weight=0.25,
        gibberish_weight=0.0,
        answer_weight=0.0,
        outside_weight=0.0,
        include_tags=False,
        missing_strategy_policy="zero",
    )

    cases = [
        (
            "valid_multiline",
            "<strategy>\nCheck units and compare options.\n</strategy>\n<execute>\nMolar mass matches option B.\n</execute>\n<answer>\nB\n</answer>",
            {"has_strategy": True, "has_execute": True, "has_answer": True},
        ),
        (
            "preamble_and_epilogue_zero",
            "Sure.\n<strategy>Use elimination.</strategy><execute>Option C fits.</execute><answer>C</answer>\nDone.",
            {"has_strategy": True, "has_execute": True, "has_answer": True},
        ),
        (
            "mixed_case_tags",
            "<Strategy>Plan with uppercase-ish tags.</Strategy><EXECUTE>Solve.</EXECUTE><Answer>D</Answer>",
            {"has_strategy": True, "has_execute": True, "has_answer": True},
        ),
        (
            "empty_strategy",
            "<strategy>   </strategy><execute>Still solve.</execute><answer>A</answer>",
            {"has_strategy": True, "has_execute": True, "has_answer": True},
        ),
        (
            "repeated_strategy_uses_both",
            "<strategy>First plan.</strategy><strategy>Second plan.</strategy><execute>Run.</execute><answer>B</answer>",
            {"has_strategy": True, "has_execute": True, "has_answer": True},
        ),
        (
            "missing_closing_strategy_zero",
            "<strategy>Plan without close.<execute>Run.</execute><answer>A</answer>",
            {"has_strategy": False, "has_execute": True, "has_answer": True},
        ),
        (
            "no_tags_zero",
            "I think the answer is A.",
            {"has_strategy": False, "has_execute": False, "has_answer": False},
        ),
    ]
    for name, text, must_have in cases:
        run_case(name, text, tokenizer, cfg, must_have)

    full_cfg = StrategyTokenWeightingConfig(enable=True, missing_strategy_policy="full")
    ids = tokenizer.encode("No strategy tags but fallback is full.", add_special_tokens=False)
    weights, info = build_strategy_loss_weights(ids, tokenizer, full_cfg)
    assert info["used_fallback"] is True
    assert weights == [1.0] * len(ids)
    print("[ok] missing_strategy_policy_full")

    tag_cfg = StrategyTokenWeightingConfig(enable=True, include_tags=True, missing_strategy_policy="zero")
    ids = tokenizer.encode("<strategy>Plan.</strategy><execute>Run.</execute><answer>A</answer>", add_special_tokens=False)
    weights, _ = build_strategy_loss_weights(ids, tokenizer, tag_cfg)
    decoded_tokens = [tokenizer.decode([idx], skip_special_tokens=True) for idx in ids]
    strategy_tag_weights = [weight for token, weight in zip(decoded_tokens, weights, strict=True) if token.lower() in {"<strategy>", "</strategy>"}]
    assert strategy_tag_weights and all(weight == tag_cfg.strategy_weight for weight in strategy_tag_weights)
    print("[ok] include_tags_weights_boundary_tags")

    gib_cfg = StrategyTokenWeightingConfig(
        enable=True,
        strategy_weight=0.0,
        execute_weight=0.0,
        gibberish_weight=1.0,
        answer_weight=0.0,
        outside_weight=0.0,
        required_tag="gibberish",
        missing_strategy_policy="zero",
    )
    text = "<gibberish>zorpa flen dax</gibberish><answer>A</answer>"
    ids = tokenizer.encode(text, add_special_tokens=False)
    weights, info = build_strategy_loss_weights(ids, tokenizer, gib_cfg)
    decoded_tokens = [tokenizer.decode([idx], skip_special_tokens=True) for idx in ids]
    assert info["has_gibberish"] is True
    assert any(weight == 1.0 for token, weight in zip(decoded_tokens, weights, strict=True) if token == "zorpa")
    assert all(weight == 0.0 for token, weight in zip(decoded_tokens, weights, strict=True) if token == "A")
    print("[ok] gibberish_only_weights")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-tokenizer", default=None)
    args = parser.parse_args()

    if args.hf_tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.hf_tokenizer, trust_remote_code=True)
    else:
        tokenizer = TinyOffsetTokenizer()
    run_all(tokenizer)


if __name__ == "__main__":
    main()
