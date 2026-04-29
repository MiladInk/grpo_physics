#!/usr/bin/env python
"""Bake a transformed SciKnowEval-style dataset to disk.

Loads a source dataset dir (with train.json/test.json carrying `choices_raw`,
`answer`, `prompt`, `description`, ...), applies a choice-layout transform
(e.g. "always place the correct answer at letter A", "make the answer
distribution uniform per choice-count bucket", or "make letter A appear at a
target percentage"), shows before/after previews, asks for approval, then
writes a new sibling dataset dir with transformed train/test JSON + parquet,
plus a `.transform_manifest.json` for provenance.

The correctness-critical invariants enforced by `remap_row`:
  - the text at the new `answer` letter equals the original correct text;
  - the set of populated choice texts is preserved (no content lost/duplicated);
  - the number of populated choices (2 or 4) is preserved;
  - the rendered prompt's choice block matches the new `choices_raw`.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

LABELS = ["A", "B", "C", "D"]
PROMPT_SUFFIX = "\nPlease reason step by step."


def populated_letters(choices_raw: dict) -> list[str]:
    return [L for L in LABELS if choices_raw.get(L) is not None]


def extract_choice_block_and_question(prompt: str) -> tuple[str, str]:
    if not prompt.endswith(PROMPT_SUFFIX):
        raise ValueError(f"Prompt does not end with expected suffix: ...{prompt[-80:]!r}")
    body = prompt[: -len(PROMPT_SUFFIX)]
    marker = "\n\nA: "
    idx = body.rfind(marker)
    if idx < 0:
        raise ValueError("Could not find choice block (\\n\\nA: ) in prompt")
    question = body[:idx]
    choice_block = body[idx + 2 :]
    return question, choice_block


def rebuild_prompt(question: str, choices_raw: dict) -> str:
    lines = [f"{L}: {choices_raw[L]}" for L in LABELS if choices_raw.get(L) is not None]
    return question + "\n\n" + "\n".join(lines) + PROMPT_SUFFIX


def remap_row(row: dict, target_letter: str, rng: random.Random) -> dict:
    choices_raw = row["choices_raw"]
    old_answer = row["answer"]
    pop = populated_letters(choices_raw)
    if old_answer not in pop:
        raise ValueError(f"row idx={row.get('idx')}: answer {old_answer} not in populated {pop}")
    if target_letter not in pop:
        raise ValueError(
            f"target_letter={target_letter} not in populated letters {pop} "
            f"(row idx={row.get('idx')}). Pick a letter present in every row."
        )
    correct_text = choices_raw[old_answer]
    distractors = [choices_raw[L] for L in pop if L != old_answer]
    rng.shuffle(distractors)

    new_choices = {L: None for L in LABELS}
    new_choices[target_letter] = correct_text
    d_iter = iter(distractors)
    for L in pop:
        if L == target_letter:
            continue
        new_choices[L] = next(d_iter)

    old_texts = sorted(v for v in choices_raw.values() if v is not None)
    new_texts = sorted(v for v in new_choices.values() if v is not None)
    assert old_texts == new_texts, "choice text set changed during remap"
    assert new_choices[target_letter] == correct_text

    question, _ = extract_choice_block_and_question(row["prompt"])
    new_row = dict(row)
    new_row["choices_raw"] = new_choices
    new_row["answer"] = target_letter
    new_row["prompt"] = rebuild_prompt(question, new_choices)
    return new_row


def plan_fix_letter(rows: list[dict], letter: str) -> list[str]:
    if letter not in LABELS:
        raise ValueError(f"letter must be one of {LABELS}, got {letter}")
    targets = []
    for r in rows:
        pop = populated_letters(r["choices_raw"])
        if letter not in pop:
            raise ValueError(
                f"fix_letter={letter} not representable in row idx={r.get('idx')} "
                f"with populated letters {pop}. Use 'A' for mixed 2/4-choice datasets."
            )
        targets.append(letter)
    return targets


def plan_uniform(rows: list[dict], rng: random.Random) -> list[str]:
    bucket_idx: dict[int, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        bucket_idx[len(populated_letters(r["choices_raw"]))].append(i)
    targets: list[str | None] = [None] * len(rows)
    for k, idxs in bucket_idx.items():
        letters = LABELS[:k]
        n = len(idxs)
        base = n // k
        rem = n % k
        order = list(letters)
        rng.shuffle(order)
        plus_one = set(order[:rem])
        pool: list[str] = []
        for L in letters:
            pool.extend([L] * (base + (1 if L in plus_one else 0)))
        assert len(pool) == n
        rng.shuffle(pool)
        for pos, i in enumerate(idxs):
            targets[i] = pool[pos]
    assert all(t is not None for t in targets)
    return targets  # type: ignore[return-value]


def _largest_remainder_counts(weights: dict[str, float], n: int, rng: random.Random) -> dict[str, int]:
    raw = {L: weights[L] * n for L in weights}
    counts = {L: int(raw[L]) for L in weights}
    remaining = n - sum(counts.values())
    if remaining:
        # Shuffle before sorting so exact fractional ties are reproducible but
        # do not systematically favor earlier labels.
        tied = list(weights)
        rng.shuffle(tied)
        tied.sort(key=lambda L: raw[L] - counts[L], reverse=True)
        for L in tied[:remaining]:
            counts[L] += 1
    return counts


def plan_target_pct(rows: list[dict], rng: random.Random, letter: str, target_pct: float) -> list[str]:
    if letter not in LABELS:
        raise ValueError(f"letter must be one of {LABELS}, got {letter}")
    if not (0 <= target_pct <= 100):
        raise ValueError(f"target_pct must be in [0, 100], got {target_pct}")

    bucket_idx: dict[int, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        pop = populated_letters(r["choices_raw"])
        if letter not in pop:
            raise ValueError(
                f"target_pct letter={letter} not representable in row idx={r.get('idx')} "
                f"with populated letters {pop}."
            )
        bucket_idx[len(pop)].append(i)

    targets: list[str | None] = [None] * len(rows)
    target_weight = target_pct / 100.0
    for k, idxs in bucket_idx.items():
        letters = LABELS[:k]
        if k == 1 and target_weight != 1.0:
            raise ValueError("single-choice rows can only represent target_pct=100")
        other_letters = [L for L in letters if L != letter]
        other_weight = (1.0 - target_weight) / len(other_letters) if other_letters else 0.0
        weights = {L: (target_weight if L == letter else other_weight) for L in letters}
        counts = _largest_remainder_counts(weights, len(idxs), rng)
        pool: list[str] = []
        for L in letters:
            pool.extend([L] * counts[L])
        assert len(pool) == len(idxs)
        rng.shuffle(pool)
        for pos, i in enumerate(idxs):
            targets[i] = pool[pos]

    assert all(t is not None for t in targets)
    return targets  # type: ignore[return-value]


STRATEGIES = {
    "fix_letter": {
        "needs_letter": True,
        "needs_target_pct": False,
        "plan": lambda rows, rng, letter, target_pct: plan_fix_letter(rows, letter),
    },
    "target_pct": {
        "needs_letter": True,
        "needs_target_pct": True,
        "plan": lambda rows, rng, letter, target_pct: plan_target_pct(rows, rng, letter, target_pct),
    },
    "uniform": {
        "needs_letter": False,
        "needs_target_pct": False,
        "plan": lambda rows, rng, letter, target_pct: plan_uniform(rows, rng),
    },
}


def transform_rows(
    rows: list[dict],
    strategy: str,
    letter: str | None,
    rng: random.Random,
    target_pct: float | None = None,
) -> list[dict]:
    spec = STRATEGIES[strategy]
    targets = spec["plan"](rows, rng, letter, target_pct)
    return [remap_row(r, t, rng) for r, t in zip(rows, targets)]


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def format_preview(old: dict, new: dict, max_chars: int = 240) -> str:
    def trunc(s: str) -> str:
        s = s.replace("\n", " ")
        return s if len(s) <= max_chars else s[: max_chars - 3] + "..."

    def fmt(row):
        cr = row["choices_raw"]
        lines = [f"  answer: {row['answer']}"]
        for L in LABELS:
            v = cr.get(L)
            if v is None:
                continue
            marker = " <-- correct" if L == row["answer"] else ""
            lines.append(f"    {L}: {trunc(v)}{marker}")
        return "\n".join(lines)

    return (
        f"--- BEFORE (idx={old.get('idx')}) ---\n{fmt(old)}\n"
        f"--- AFTER  (idx={new.get('idx')}) ---\n{fmt(new)}"
    )


def summarize_distribution(rows: list[dict]) -> str:
    by_k: dict[int, Counter] = defaultdict(Counter)
    for r in rows:
        k = len(populated_letters(r["choices_raw"]))
        by_k[k][r["answer"]] += 1
    parts = []
    for k in sorted(by_k):
        total = sum(by_k[k].values())
        dist = ", ".join(f"{L}={by_k[k][L]}" for L in LABELS[:k])
        parts.append(f"  {k}-choice (n={total}): {dist}")
    return "\n".join(parts) if parts else "  (empty)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src_dir", required=True, help="Source dir, e.g. ourdatasets/sciknoweval/chemistry")
    parser.add_argument("--out_dir", required=True, help="Destination dir, e.g. ourdatasets/sciknoweval/chemistry-A")
    parser.add_argument("--strategy", required=True, choices=sorted(STRATEGIES))
    parser.add_argument("--letter", default=None, help="Target letter for fix_letter (A/B/C/D)")
    parser.add_argument(
        "--target_pct",
        type=float,
        default=None,
        help="Target answer percentage for --letter under strategy=target_pct, e.g. 30 for A30.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_previews", type=int, default=10)
    parser.add_argument("--yes", action="store_true", help="Skip interactive approval")
    parser.add_argument("--skip_parquet", action="store_true", help="Write JSON only; skip parquet preprocessing")
    args = parser.parse_args()

    spec = STRATEGIES[args.strategy]
    if spec["needs_letter"] and args.letter not in LABELS:
        parser.error("--letter must be one of A/B/C/D for this strategy")
    if spec["needs_target_pct"] and args.target_pct is None:
        parser.error("--target_pct is required for target_pct strategy")
    if not spec["needs_target_pct"] and args.target_pct is not None:
        parser.error("--target_pct is only valid for target_pct strategy")

    src = Path(args.src_dir).resolve()
    out = Path(args.out_dir).resolve()
    if out == src:
        parser.error("out_dir must differ from src_dir")
    if out.exists() and any(out.iterdir()):
        parser.error(f"out_dir {out} already exists and is non-empty; refuse to overwrite")

    rng = random.Random(args.seed)

    print(f"Loading source from {src}")
    splits = {}
    for name in ("train", "test"):
        p = src / f"{name}.json"
        if not p.exists():
            parser.error(f"Missing {p}")
        splits[name] = load_jsonl(p)
        print(f"  {name}: {len(splits[name])} rows")

    transformed = {}
    for name, rows in splits.items():
        split_seed = rng.randint(0, 2**32 - 1)
        transformed[name] = transform_rows(
            rows,
            args.strategy,
            args.letter,
            random.Random(split_seed),
            target_pct=args.target_pct,
        )

    print("\n=== PREVIEW (train) ===")
    n_preview = min(args.num_previews, len(splits["train"]))
    preview_rng = random.Random(args.seed + 1)
    idxs = preview_rng.sample(range(len(splits["train"])), n_preview)
    for i in idxs:
        print(format_preview(splits["train"][i], transformed["train"][i]))
        print()

    print("=== Answer distribution ===")
    for name in ("train", "test"):
        print(f"[source {name}]\n{summarize_distribution(splits[name])}")
        print(f"[transformed {name}]\n{summarize_distribution(transformed[name])}")

    if not args.yes:
        resp = input(f"\nWrite transformed dataset to {out} ? [y/N] ").strip().lower()
        if resp != "y":
            print("Aborted. Nothing written.")
            return

    out.mkdir(parents=True, exist_ok=True)
    for name, rows in transformed.items():
        write_jsonl(out / f"{name}.json", rows)
        print(f"Wrote {out / f'{name}.json'} ({len(rows)} rows)")

    manifest = {
        "source_dir": str(src),
        "strategy": args.strategy,
        "letter": args.letter,
        "target_pct": args.target_pct,
        "seed": args.seed,
        "num_train": len(transformed["train"]),
        "num_test": len(transformed["test"]),
    }
    (out / ".transform_manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / ".choices_raw_ready").touch()
    print(f"Wrote manifest {out / '.transform_manifest.json'}")

    if not args.skip_parquet:
        from data.preprocess import run_proprocessing

        print("Running parquet preprocessing...")
        run_proprocessing(str(out))

    print("Done.")


if __name__ == "__main__":
    main()
