"""Correctness tests for scripts/transform_choice_dataset.py.

These are pure-function tests over synthetic rows — no dataset IO, no parquet.
The critical invariants (enforced here):
  - the text at the new `answer` letter equals the original correct text;
  - set of populated choice texts is preserved;
  - number of populated choices (2 or 4) is preserved;
  - the rebuilt prompt's choice block agrees with `choices_raw`;
  - fix_letter yields `answer==letter` for every row;
  - uniform produces near-uniform answer distribution within each choice-count bucket;
  - target_pct produces the requested answer-letter distribution;
  - results are reproducible given the same seed.
"""
from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.transform_choice_dataset import (  # noqa: E402
    LABELS,
    PROMPT_SUFFIX,
    extract_choice_block_and_question,
    plan_fix_letter,
    plan_target_pct,
    plan_uniform,
    populated_letters,
    rebuild_prompt,
    remap_row,
    transform_rows,
)


def _make_row(idx: int, populated: list[str], answer: str) -> dict:
    assert answer in populated
    choices = {L: None for L in LABELS}
    for L in populated:
        choices[L] = f"text-{idx}-{L}"
    question = f"Question {idx}?"
    choice_block = "\n".join(f"{L}: {choices[L]}" for L in populated)
    prompt = question + "\n\n" + choice_block + PROMPT_SUFFIX
    return {
        "idx": idx,
        "kind": "mcq",
        "choices_raw": choices,
        "answer": answer,
        "prompt": prompt,
        "description": question + " The solution will be evaluated in a mcq environment.",
        "system": "sys",
    }


def test_remap_places_correct_text_at_target_four_choice():
    rng = random.Random(0)
    row = _make_row(1, ["A", "B", "C", "D"], "C")
    correct = row["choices_raw"]["C"]
    new = remap_row(row, "A", rng)
    assert new["answer"] == "A"
    assert new["choices_raw"]["A"] == correct


def test_remap_preserves_two_choice_layout():
    rng = random.Random(0)
    row = _make_row(2, ["A", "B"], "B")
    correct = row["choices_raw"]["B"]
    new = remap_row(row, "A", rng)
    assert new["answer"] == "A"
    assert new["choices_raw"]["A"] == correct
    assert new["choices_raw"]["B"] is not None
    assert new["choices_raw"]["C"] is None
    assert new["choices_raw"]["D"] is None


def test_remap_preserves_text_set_no_duplicates_no_loss():
    rng = random.Random(42)
    row = _make_row(3, ["A", "B", "C", "D"], "B")
    new = remap_row(row, "D", rng)
    old_set = sorted(v for v in row["choices_raw"].values() if v is not None)
    new_set = sorted(v for v in new["choices_raw"].values() if v is not None)
    assert old_set == new_set


def test_remap_rejects_target_letter_absent_in_row():
    rng = random.Random(0)
    row = _make_row(4, ["A", "B"], "B")
    with pytest.raises(ValueError):
        remap_row(row, "C", rng)


def test_remap_rebuilds_prompt_consistent_with_choices_raw():
    rng = random.Random(0)
    row = _make_row(5, ["A", "B", "C", "D"], "D")
    new = remap_row(row, "A", rng)
    question, choice_block = extract_choice_block_and_question(new["prompt"])
    assert question == "Question 5?"
    expected_block = "\n".join(
        f"{L}: {new['choices_raw'][L]}" for L in LABELS if new["choices_raw"][L] is not None
    )
    assert choice_block == expected_block
    assert new["prompt"] == rebuild_prompt(question, new["choices_raw"])


def test_fix_letter_A_on_mixed_2_and_4_choice_dataset():
    rows = [
        _make_row(0, ["A", "B", "C", "D"], "C"),
        _make_row(1, ["A", "B"], "B"),
        _make_row(2, ["A", "B", "C", "D"], "A"),
        _make_row(3, ["A", "B"], "A"),
    ]
    rng = random.Random(0)
    original_correct_texts = [r["choices_raw"][r["answer"]] for r in rows]
    original_pop_counts = [len(populated_letters(r["choices_raw"])) for r in rows]

    out = transform_rows(rows, "fix_letter", "A", rng)

    for orig_txt, orig_k, new_row in zip(original_correct_texts, original_pop_counts, out):
        assert new_row["answer"] == "A"
        assert new_row["choices_raw"]["A"] == orig_txt  # correct text landed at A
        assert len(populated_letters(new_row["choices_raw"])) == orig_k


def test_fix_letter_C_rejects_dataset_with_two_choice_rows():
    rows = [_make_row(0, ["A", "B", "C", "D"], "A"), _make_row(1, ["A", "B"], "A")]
    with pytest.raises(ValueError):
        plan_fix_letter(rows, "C")


def test_uniform_perfectly_balanced_when_divisible():
    rows = []
    rows += [_make_row(i, ["A", "B", "C", "D"], "A") for i in range(40)]
    rows += [_make_row(i, ["A", "B"], "A") for i in range(40, 60)]
    out = transform_rows(rows, "uniform", None, random.Random(7))
    four = Counter(
        r["answer"] for r in out if len(populated_letters(r["choices_raw"])) == 4
    )
    two = Counter(
        r["answer"] for r in out if len(populated_letters(r["choices_raw"])) == 2
    )
    assert dict(four) == {"A": 10, "B": 10, "C": 10, "D": 10}
    assert dict(two) == {"A": 10, "B": 10}


def test_uniform_near_balanced_with_remainder():
    rows = [_make_row(i, ["A", "B", "C", "D"], "A") for i in range(41)]
    out = transform_rows(rows, "uniform", None, random.Random(3))
    counts = sorted(Counter(r["answer"] for r in out).values())
    assert counts == [10, 10, 10, 11]


def test_uniform_preserves_correct_text_per_row():
    """Hardest invariant: for every row, the new answer letter's text must equal the old correct text."""
    rng_choice = random.Random(123)
    rows = []
    for i in range(50):
        k = 4 if i % 2 == 0 else 2
        pop = LABELS[:k]
        ans = rng_choice.choice(pop)
        rows.append(_make_row(i, pop, ans))
    original_correct = [r["choices_raw"][r["answer"]] for r in rows]
    out = transform_rows(rows, "uniform", None, random.Random(5))
    new_correct = [r["choices_raw"][r["answer"]] for r in out]
    assert original_correct == new_correct


def test_target_pct_hits_requested_four_choice_distribution():
    rows = [_make_row(i, ["A", "B", "C", "D"], "B") for i in range(100)]
    out = transform_rows(rows, "target_pct", "A", random.Random(11), target_pct=30)
    counts = Counter(r["answer"] for r in out)
    assert counts["A"] == 30
    assert sorted(counts[L] for L in ["B", "C", "D"]) == [23, 23, 24]


def test_target_pct_uses_largest_remainder_for_non_divisible_sizes():
    rows = [_make_row(i, ["A", "B", "C", "D"], "C") for i in range(41)]
    targets = plan_target_pct(rows, random.Random(2), "A", 35)
    counts = Counter(targets)
    assert counts["A"] == 14
    assert sorted(counts[L] for L in ["B", "C", "D"]) == [9, 9, 9]


def test_target_pct_preserves_correct_text_per_row():
    rng_choice = random.Random(1234)
    rows = []
    for i in range(80):
        ans = rng_choice.choice(LABELS)
        rows.append(_make_row(i, LABELS, ans))
    original_correct = [r["choices_raw"][r["answer"]] for r in rows]
    out = transform_rows(rows, "target_pct", "A", random.Random(5), target_pct=65)
    assert Counter(r["answer"] for r in out)["A"] == 52
    new_correct = [r["choices_raw"][r["answer"]] for r in out]
    assert original_correct == new_correct


def test_target_pct_rejects_target_letter_absent_in_row():
    rows = [_make_row(0, ["A", "B"], "A"), _make_row(1, ["A", "B", "C", "D"], "D")]
    with pytest.raises(ValueError):
        plan_target_pct(rows, random.Random(0), "C", 25)


def test_fix_letter_preserves_correct_text_per_row():
    rng_choice = random.Random(7)
    rows = []
    for i in range(30):
        ans = rng_choice.choice(LABELS)
        rows.append(_make_row(i, LABELS, ans))
    original_correct = [r["choices_raw"][r["answer"]] for r in rows]
    out = transform_rows(rows, "fix_letter", "B", random.Random(0))
    for r in out:
        assert r["answer"] == "B"
    new_correct = [r["choices_raw"][r["answer"]] for r in out]
    assert original_correct == new_correct


def test_reproducibility_with_same_seed_uniform():
    rows = [_make_row(i, ["A", "B", "C", "D"], "B") for i in range(30)]
    a = transform_rows(rows, "uniform", None, random.Random(1))
    b = transform_rows(rows, "uniform", None, random.Random(1))
    assert [r["answer"] for r in a] == [r["answer"] for r in b]
    assert [r["choices_raw"] for r in a] == [r["choices_raw"] for r in b]
    assert [r["prompt"] for r in a] == [r["prompt"] for r in b]


def test_plan_uniform_bucket_sizes_match_input():
    rows = []
    rows += [_make_row(i, ["A", "B", "C", "D"], "A") for i in range(17)]
    rows += [_make_row(i, ["A", "B"], "A") for i in range(17, 17 + 9)]
    targets = plan_uniform(rows, random.Random(0))
    assert len(targets) == len(rows)
    for r, t in zip(rows, targets):
        assert t in populated_letters(r["choices_raw"])


def test_prompt_preserved_for_rows_where_no_remap_needed():
    """If the correct answer happens to already be at the target letter, text set must still be preserved."""
    rng = random.Random(0)
    row = _make_row(99, ["A", "B", "C", "D"], "A")
    new = remap_row(row, "A", rng)
    assert new["answer"] == "A"
    assert new["choices_raw"]["A"] == row["choices_raw"]["A"]
    old_set = sorted(v for v in row["choices_raw"].values() if v is not None)
    new_set = sorted(v for v in new["choices_raw"].values() if v is not None)
    assert old_set == new_set
