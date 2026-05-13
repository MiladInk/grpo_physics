"""Tests for choice permutation utilities used in GRPO MCQ training."""

import copy
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from verl.protocol import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.utils.choice_permutation import (
    LABELS,
    apply_perm_to_ground_truth,
    apply_perm_to_prompt_messages,
    random_display_labels,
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

TWO_CHOICE_RAW = {"A": "fluoresces", "B": "does not fluoresce"}
TWO_CHOICE_MESSAGES = [
    {
        "role": "user",
        "content": (
            "Which mutant is brighter?\n\n"
            "A: fluoresces\n"
            "B: does not fluoresce\n"
            "Please reason step by step."
        ),
    }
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


def test_prompt_random_display_labels_rewrite_choices_and_system():
    """Random-label mode should show non-ABCD labels and update the answer instruction."""
    perm = ["C", "A", "D", "B"]
    display_labels = ["M", "Q", "T", "Z"]
    new_msgs = apply_perm_to_prompt_messages(
        ORIGINAL_MESSAGES,
        CHOICES_RAW,
        QUESTION_TEXT,
        perm,
        display_labels=display_labels,
    )

    user_content = next(m["content"] for m in new_msgs if m["role"] == "user")
    system_content = next(m["content"] for m in new_msgs if m["role"] == "system")

    assert "M: digestion" in user_content
    assert "Q: photosynthesis" in user_content
    assert "A: digestion" not in user_content
    assert "(M, Q, T, or Z)" in system_content


def test_prompt_choices_replaced_two_choice():
    """Two-choice MCQs should only permute the available labels."""
    perm = ["B", "A"]
    new_msgs = apply_perm_to_prompt_messages(TWO_CHOICE_MESSAGES, TWO_CHOICE_RAW, "Which mutant is brighter?", perm)
    user_content = next(m["content"] for m in new_msgs if m["role"] == "user")
    assert "A: does not fluoresce" in user_content
    assert "B: fluoresces" in user_content
    assert "C:" not in user_content
    assert "D:" not in user_content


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


def test_apply_perm_two_choice_ground_truth():
    """Ground-truth remapping should work for two-choice MCQs as well."""
    perm = ["B", "A"]
    new_gt = apply_perm_to_ground_truth("A", perm, labels=["A", "B"])
    assert new_gt == "B"


def test_apply_perm_ground_truth_random_display_labels():
    """Ground truth can be remapped onto arbitrary display labels."""
    perm = ["C", "A", "D", "B"]
    display_labels = ["M", "Q", "T", "Z"]
    assert apply_perm_to_ground_truth("A", perm, display_labels=display_labels) == "Q"


def test_reward_correct_with_random_display_label():
    """A correct non-ABCD display label should get reward and count as formatted."""
    model_output = "<reasoning>Because it uses light.</reasoning><answer>Q</answer>"
    result = mcq.compute_score(model_output, "Q")
    assert result["score"] == 1.0
    assert result["incorrect_format"] == 1


def test_strict_answer_only_reward_rejects_reasoning():
    model_output = "<reasoning>Because it uses light.</reasoning><answer>A</answer>"
    result = mcq.compute_score(model_output, "A", strict_answer_only=True)
    assert result["score"] == 0.0
    assert result["strict_answer_only_format"] == 0


def test_strict_answer_only_reward_accepts_single_answer_tag():
    model_output = "<answer>\nQ\n</answer>"
    result = mcq.compute_score(model_output, "Q", strict_answer_only=True)
    assert result["score"] == 1.0
    assert result["strict_answer_only_format"] == 1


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


def test_random_display_labels_are_non_abcd_and_reproducible():
    """Random-label mode samples distinct labels outside the canonical answer slots."""
    rng1 = random.Random(123)
    rng2 = random.Random(123)
    labels1 = random_display_labels(4, rng1)
    labels2 = random_display_labels(4, rng2)
    assert labels1 == labels2
    assert len(set(labels1)) == 4
    assert not set(labels1).intersection(set(LABELS))


# ---------------------------------------------------------------------------
# 6. Non-MCQ samples fall back to plain copy
# ---------------------------------------------------------------------------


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


def test_repeated_batch_raw_prompt_matches_gen_batch_for_union():
    """Repeated training metadata should match the permuted rollout metadata before union()."""
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            rollout=SimpleNamespace(choice_permutation_mode="within_group", choice_label_mode="canonical")
        )
    )

    batch = DataProto.from_dict(
        tensors={"dummy": torch.zeros(1, 1)},
        non_tensors={
            "raw_prompt": np.array([ORIGINAL_MESSAGES], dtype=object),
            "reward_model": np.array([{"ground_truth": "A"}], dtype=object),
            "extra_info": np.array(
                [{"choices_raw": CHOICES_RAW, "description": QUESTION_TEXT}],
                dtype=object,
            ),
        }
    )
    gen_batch = DataProto.from_dict(
        tensors={"dummy": torch.zeros(1, 1)},
        non_tensors={
            "raw_prompt": np.array([ORIGINAL_MESSAGES], dtype=object),
        }
    )

    expanded_gen, perms = RayPPOTrainer._repeat_gen_batch_with_choice_permutation(trainer, gen_batch, batch, n=2)
    repeated_batch = RayPPOTrainer._repeat_batch_with_permuted_ground_truth(trainer, batch, n=2, perms=perms)

    repeated_batch.union(expanded_gen)

    assert np.array_equal(repeated_batch.non_tensor_batch["raw_prompt"], expanded_gen.non_tensor_batch["raw_prompt"])


def test_repeated_batch_random_display_labels_update_ground_truth_and_prompt():
    """Trainer repeat path should carry random display labels into prompts and rewards."""
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            rollout=SimpleNamespace(choice_permutation_mode="across_epoch", choice_label_mode="random_alphabet")
        )
    )

    batch = DataProto.from_dict(
        tensors={"dummy": torch.zeros(1, 1)},
        non_tensors={
            "raw_prompt": np.array([ORIGINAL_MESSAGES], dtype=object),
            "reward_model": np.array([{"ground_truth": "A"}], dtype=object),
            "extra_info": np.array(
                [{"choices_raw": CHOICES_RAW, "description": QUESTION_TEXT}],
                dtype=object,
            ),
        }
    )
    gen_batch = DataProto.from_dict(
        tensors={"dummy": torch.zeros(1, 1)},
        non_tensors={
            "raw_prompt": np.array([ORIGINAL_MESSAGES], dtype=object),
        }
    )

    expanded_gen, perms = RayPPOTrainer._repeat_gen_batch_with_choice_permutation(trainer, gen_batch, batch, n=2)
    repeated_batch = RayPPOTrainer._repeat_batch_with_permuted_ground_truth(trainer, batch, n=2, perms=perms)

    repeated_batch.union(expanded_gen)

    assert np.array_equal(repeated_batch.non_tensor_batch["raw_prompt"], expanded_gen.non_tensor_batch["raw_prompt"])
    gts = [rm["ground_truth"] for rm in repeated_batch.non_tensor_batch["reward_model"]]
    assert len(set(gts)) == 1
    assert gts[0] not in LABELS
    user_content = next(m["content"] for m in repeated_batch.non_tensor_batch["raw_prompt"][0] if m["role"] == "user")
    assert f"{gts[0]}: photosynthesis" in user_content


def test_choice_dist_metrics_include_full_random_label_alphabet():
    """Random-label diagnostics should not count valid E-Z labels as invalid."""
    metrics = RayPPOTrainer._compute_choice_dist_metrics(["A", "Q", "Z", "bad", None], prefix="train/choice_dist")

    assert metrics["train/choice_dist/A"] == pytest.approx(0.25)
    assert metrics["train/choice_dist/Q"] == pytest.approx(0.25)
    assert metrics["train/choice_dist/Z"] == pytest.approx(0.25)
    assert metrics["train/choice_dist/invalid"] == pytest.approx(0.25)


def test_drop_rollout_echoed_raw_prompt_before_union():
    """Trainer should ignore rollout-echoed raw_prompt and keep its own trainer-side copy."""
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer_batch = DataProto.from_dict(
        tensors={"dummy": torch.zeros(1, 1)},
        non_tensors={
            "raw_prompt": np.array([ORIGINAL_MESSAGES], dtype=object),
        },
    )
    rollout_output = DataProto.from_dict(
        tensors={"responses": torch.zeros(1, 1, dtype=torch.long)},
        non_tensors={
            "raw_prompt": np.array([[{"role": "user", "content": "different"}]], dtype=object),
        },
    )

    rollout_output = RayPPOTrainer._drop_rollout_echoed_non_tensor_fields(rollout_output)
    merged = trainer_batch.union(rollout_output)

    assert "raw_prompt" in merged.non_tensor_batch
    assert np.array_equal(merged.non_tensor_batch["raw_prompt"], np.array([ORIGINAL_MESSAGES], dtype=object))
