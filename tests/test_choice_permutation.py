"""Tests for choice permutation utilities used in GRPO MCQ training."""

import copy
import random

import pytest

from verl.utils.choice_permutation import (
    LABELS,
    apply_perm_to_ground_truth,
    apply_perm_to_prompt_messages,
    parse_choices_from_messages,
    random_permutation,
)
from verl.utils.reward_score.feedback import mcq


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

CHOICES_RAW = {"A": "photosynthesis", "B": "osmosis", "C": "digestion", "D": "cancer"}
QUESTION_TEXT = "Which process converts light energy into chemical energy in plants?"
ORIGINAL_MESSAGES = [
    {"role": "system", "content": "Pick the right answer."},
    {
        "role": "user",
        "content": (
            f"{QUESTION_TEXT}\n\n"
            "A: photosynthesis\n"
            "B: osmosis\n"
            "C: digestion\n"
            "D: cancer\n"
            "Please reason step by step."
        ),
    },
]


# ---------------------------------------------------------------------------
# 1. apply_perm_to_ground_truth
# ---------------------------------------------------------------------------

def test_apply_perm_identity():
    """Identity permutation leaves the ground truth unchanged."""
    for label in LABELS:
        assert apply_perm_to_ground_truth(label, list(LABELS)) == label


def test_apply_perm_known():
    """Known permutation maps correctly."""
    perm = ["C", "A", "D", "B"]  # new A=old C, new B=old A, new C=old D, new D=old B
    # original 'A' is now at position 1 → new label 'B'
    assert apply_perm_to_ground_truth("A", perm) == "B"
    # original 'C' is now at position 0 → new label 'A'
    assert apply_perm_to_ground_truth("C", perm) == "A"
    # original 'D' is now at position 2 → new label 'C'
    assert apply_perm_to_ground_truth("D", perm) == "C"
    # original 'B' is now at position 3 → new label 'D'
    assert apply_perm_to_ground_truth("B", perm) == "D"


def test_apply_perm_round_trip():
    """Applying a permutation then its inverse recovers the original letter."""
    rng = random.Random(42)
    for _ in range(50):
        perm = random_permutation(rng)
        for orig in LABELS:
            permuted = apply_perm_to_ground_truth(orig, perm)
            # Build inverse: inv[perm[i]] -> LABELS[i]
            inverse = [None] * 4
            for i, p in enumerate(perm):
                inverse[LABELS.index(p)] = LABELS[i]
            recovered = apply_perm_to_ground_truth(permuted, inverse)
            assert recovered == orig


# ---------------------------------------------------------------------------
# 2. random_permutation is bijective
# ---------------------------------------------------------------------------

def test_permutation_is_bijective():
    """Every permutation returned is a valid 4-label permutation."""
    rng = random.Random(0)
    for _ in range(100):
        perm = random_permutation(rng)
        assert sorted(perm) == sorted(LABELS), f"Not a permutation: {perm}"
        assert len(set(perm)) == 4, f"Duplicate labels: {perm}"


# ---------------------------------------------------------------------------
# 3. apply_perm_to_prompt_messages replaces choices correctly
# ---------------------------------------------------------------------------

def test_prompt_choices_replaced():
    """After applying a permutation, the user message contains permuted choices in order."""
    perm = ["C", "A", "D", "B"]  # new A=digestion, new B=photosynthesis, new C=cancer, new D=osmosis
    new_msgs = apply_perm_to_prompt_messages(ORIGINAL_MESSAGES, CHOICES_RAW, QUESTION_TEXT, perm)

    user_content = next(m["content"] for m in new_msgs if m["role"] == "user")

    assert "A: digestion" in user_content
    assert "B: photosynthesis" in user_content
    assert "C: cancer" in user_content
    assert "D: osmosis" in user_content
    # Original ordering should no longer match
    assert "A: photosynthesis" not in user_content


def test_prompt_question_preserved():
    """The question text is preserved unchanged in the permuted prompt."""
    perm = ["B", "C", "A", "D"]
    new_msgs = apply_perm_to_prompt_messages(ORIGINAL_MESSAGES, CHOICES_RAW, QUESTION_TEXT, perm)
    user_content = next(m["content"] for m in new_msgs if m["role"] == "user")
    assert QUESTION_TEXT in user_content


def test_prompt_system_unchanged():
    """System message is not modified by permutation."""
    perm = ["D", "C", "B", "A"]
    new_msgs = apply_perm_to_prompt_messages(ORIGINAL_MESSAGES, CHOICES_RAW, QUESTION_TEXT, perm)
    original_system = next(m["content"] for m in ORIGINAL_MESSAGES if m["role"] == "system")
    new_system = next(m["content"] for m in new_msgs if m["role"] == "system")
    assert new_system == original_system


def test_original_messages_not_mutated():
    """apply_perm_to_prompt_messages must not mutate the input messages."""
    messages_copy = copy.deepcopy(ORIGINAL_MESSAGES)
    perm = ["D", "A", "B", "C"]
    apply_perm_to_prompt_messages(ORIGINAL_MESSAGES, CHOICES_RAW, QUESTION_TEXT, perm)
    assert ORIGINAL_MESSAGES == messages_copy


# ---------------------------------------------------------------------------
# 4. Reward is correct after permutation
# ---------------------------------------------------------------------------

def test_reward_correct_with_permutation():
    """Model answering the permuted correct letter should get reward=1.0."""
    original_gt = "A"  # photosynthesis is correct
    perm = ["C", "A", "D", "B"]  # new correct letter is 'B' (photosynthesis → slot B)
    new_gt = apply_perm_to_ground_truth(original_gt, perm)
    assert new_gt == "B"

    # Model correctly identifies new label B as the answer
    model_output = "<reasoning>Because it uses light.</reasoning><answer>B</answer>"
    result = mcq.compute_score(model_output, new_gt)
    assert result["score"] == 1.0
    assert result["acc"] == 1.0


def test_reward_wrong_old_label_after_permutation():
    """Model answering the old correct letter (now wrong position) gets reward=0.0."""
    original_gt = "A"
    perm = ["C", "A", "D", "B"]  # new correct letter is 'B'
    new_gt = apply_perm_to_ground_truth(original_gt, perm)

    # Model stubbornly answers 'A' (the original correct label, now incorrect)
    model_output = "<reasoning>It must be A.</reasoning><answer>A</answer>"
    result = mcq.compute_score(model_output, new_gt)
    assert result["score"] == 0.0


# ---------------------------------------------------------------------------
# 5. n copies have distinct permutations
# ---------------------------------------------------------------------------

def test_n_copies_have_distinct_permutations():
    """With n=8, the generated permutations should not all be identical (extremely unlikely)."""
    rng = random.Random(7)
    perms = [random_permutation(rng) for _ in range(8)]
    # With 24 possible permutations and n=8, prob all equal = (1/24)^7 ≈ 1e-9
    assert len(set(tuple(p) for p in perms)) > 1, "All permutations were identical — extremely unlikely"


def test_permutations_seeded_reproducible():
    """Same seed produces the same permutation sequence."""
    rng1 = random.Random(123)
    rng2 = random.Random(123)
    for _ in range(20):
        assert random_permutation(rng1) == random_permutation(rng2)


# ---------------------------------------------------------------------------
# 6. Non-MCQ samples fall back to plain copy
# ---------------------------------------------------------------------------

def test_parse_choices_from_messages():
    """parse_choices_from_messages recovers choices_raw from a formatted prompt."""
    parsed = parse_choices_from_messages(ORIGINAL_MESSAGES)
    assert parsed == CHOICES_RAW, f"Expected {CHOICES_RAW}, got {parsed}"


def test_parse_choices_missing_returns_none():
    """parse_choices_from_messages returns None when pattern is not present."""
    msgs = [{"role": "user", "content": "What is 2+2?"}]
    assert parse_choices_from_messages(msgs) is None


def test_permutation_round_trip_via_parse():
    """Parsing choices from a permuted prompt and re-permuting gives consistent results."""
    perm = ["C", "A", "D", "B"]
    permuted_msgs = apply_perm_to_prompt_messages(ORIGINAL_MESSAGES, CHOICES_RAW, QUESTION_TEXT, perm)
    reparsed = parse_choices_from_messages(permuted_msgs)
    # After permutation: A=digestion (old C), B=photosynthesis (old A), C=cancer (old D), D=osmosis (old B)
    assert reparsed["A"] == CHOICES_RAW["C"]
    assert reparsed["B"] == CHOICES_RAW["A"]
    assert reparsed["C"] == CHOICES_RAW["D"]
    assert reparsed["D"] == CHOICES_RAW["B"]


def test_non_mcq_prompt_unchanged():
    """When choices_raw is None (non-MCQ), apply_perm_to_prompt_messages is not called
    and the caller should pass the original messages through unchanged."""
    # This test verifies the utility's contract: if choices_raw is falsy, the caller skips permutation.
    # We just verify the utility itself works correctly for a no-op call (identity perm).
    identity_perm = list(LABELS)
    new_msgs = apply_perm_to_prompt_messages(ORIGINAL_MESSAGES, CHOICES_RAW, QUESTION_TEXT, identity_perm)
    # With identity, the content should be equivalent to the original
    user_content = next(m["content"] for m in new_msgs if m["role"] == "user")
    assert "A: photosynthesis" in user_content
    assert "B: osmosis" in user_content
    assert "C: digestion" in user_content
    assert "D: cancer" in user_content
