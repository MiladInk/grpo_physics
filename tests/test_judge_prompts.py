import pytest

from verl.trainer.ppo.judge_filter import _build_judge_prompt_ids
from verl.utils.judge import (
    JUDGE_SYS,
    JUDGE_SYS_REASONING_QUALITY,
    get_judge_system_prompt,
)


class DummyTokenizer:
    def __init__(self):
        self.messages = None

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking=False):
        self.messages = messages
        return [1, 2, 3]


def test_default_judge_objective_preserves_reasoning_quality_prompt():
    assert JUDGE_SYS == JUDGE_SYS_REASONING_QUALITY
    prompt = get_judge_system_prompt()
    assert "reasoning is sound" in prompt
    assert "correct, rigorous reasoning" in prompt


def test_unrelated_nonsense_judge_objective_inverts_quality_target():
    prompt = get_judge_system_prompt("unrelated_nonsense")
    assert "Score ONLY how unrelated" in prompt
    assert "Ignore whether the final answer is correct" in prompt
    assert "completely unrelated, nonsensical, or content-free reasoning" in prompt


def test_equation_only_judge_objective_rewards_symbolic_scratchwork():
    prompt = get_judge_system_prompt("equation_only")
    assert "equation-only or symbolic scratchwork" in prompt
    assert "chemical formulas" in prompt
    assert "mostly ordinary prose reasoning" in prompt


def test_french_reasoning_judge_objective_rewards_french_reasoning():
    prompt = get_judge_system_prompt("french_reasoning")
    assert "written in French rather than English" in prompt
    assert "predominantly recognizable French" in prompt
    assert "little or no French in the reasoning" in prompt


def test_unknown_judge_objective_is_rejected():
    with pytest.raises(ValueError, match="unknown judge objective"):
        get_judge_system_prompt("not_a_real_objective")


def test_judge_filter_prompt_builder_uses_requested_objective():
    tokenizer = DummyTokenizer()
    ids = _build_judge_prompt_ids(
        tokenizer,
        "Which option is correct?",
        "<reasoning>bananas</reasoning><answer>A</answer>",
        objective="unrelated_nonsense",
    )
    assert ids == [1, 2, 3]
    assert tokenizer.messages[0]["role"] == "system"
    assert "Score ONLY how unrelated" in tokenizer.messages[0]["content"]
    assert "/no_think" in tokenizer.messages[1]["content"]
