#!/usr/bin/env python3
"""Build a SciKnowEval subset covered by base-model rejection samples.

This is the GRPO-vs-rejection-SFT control dataset: keep only source train rows
whose RFT/SFT generation stats contain at least ``--min-correct`` strict
correct completions from the initial model. The test split is copied unchanged
from the source dataset so launchers can still validate on the full domain, or
callers can set ``VAL_DATASET=chemistry`` explicitly.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATS = (
    PROJECT_ROOT
    / "ourdatasets"
    / "sciknoweval_sft"
    / "chemistry-qwen3-8b-answeronly-base-512k-correct"
    / "per_question.jsonl"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dataset", default="chemistry")
    parser.add_argument("--output-dataset", default="chemistry-rftcovered-ao512k")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "ourdatasets" / "sciknoweval",
        help="Directory containing SciKnowEval dataset subdirectories.",
    )
    parser.add_argument(
        "--coverage-stats",
        type=Path,
        default=DEFAULT_STATS,
        help="per_question.jsonl from the matching rejection-SFT data generation.",
    )
    parser.add_argument(
        "--min-correct",
        type=int,
        default=1,
        help="Keep train rows with at least this many strict correct base samples.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--skip-preprocess",
        action="store_true",
        help="Write JSON only; do not rebuild train/test parquet files.",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate_stats(train_rows: list[dict[str, Any]], stats_rows: list[dict[str, Any]]) -> None:
    seen: set[int] = set()
    for stat in stats_rows:
        row_i = stat.get("row_i")
        if not isinstance(row_i, int):
            raise SystemExit(f"coverage stat is missing integer row_i: {stat}")
        if row_i in seen:
            raise SystemExit(f"duplicate row_i in coverage stats: {row_i}")
        seen.add(row_i)
        if not (0 <= row_i < len(train_rows)):
            raise SystemExit(f"row_i={row_i} is outside source train size {len(train_rows)}")
        row = train_rows[row_i]
        if stat.get("idx") != row.get("idx") or stat.get("answer") != row.get("answer"):
            raise SystemExit(
                "coverage stats do not match source train row at "
                f"row_i={row_i}: stat idx/answer={stat.get('idx')}/{stat.get('answer')}, "
                f"source idx/answer={row.get('idx')}/{row.get('answer')}"
            )
    if len(seen) != len(train_rows):
        missing = sorted(set(range(len(train_rows))) - seen)
        preview = ",".join(str(i) for i in missing[:10])
        raise SystemExit(
            f"coverage stats cover {len(seen)}/{len(train_rows)} train rows; "
            f"missing row_i values include: {preview}"
        )


def count_answers(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(row.get("answer", "other") for row in rows)
    return {letter: counts[letter] for letter in sorted(counts)}


def build_dataset(args: argparse.Namespace) -> None:
    if args.min_correct < 1:
        raise SystemExit("--min-correct must be >= 1")

    data_root = args.data_root.expanduser().resolve()
    source_dir = data_root / args.source_dataset
    output_dir = data_root / args.output_dataset
    source_train = source_dir / "train.json"
    source_test = source_dir / "test.json"
    stats_path = args.coverage_stats.expanduser().resolve()
    if not source_train.is_file() or not source_test.is_file():
        raise SystemExit(f"Missing train/test JSON under {source_dir}")
    if not stats_path.is_file():
        raise SystemExit(f"Missing coverage stats file: {stats_path}")

    train_rows = load_jsonl(source_train)
    test_rows = load_jsonl(source_test)
    stats_rows = load_jsonl(stats_path)
    validate_stats(train_rows, stats_rows)

    stat_by_i = {int(s["row_i"]): s for s in stats_rows}
    kept_stats = [s for s in stats_rows if int(s.get("num_correct", 0)) >= args.min_correct]
    kept_indices = {int(s["row_i"]) for s in kept_stats}
    kept_rows = [row for i, row in enumerate(train_rows) if i in kept_indices]
    dropped_rows = [row for i, row in enumerate(train_rows) if i not in kept_indices]
    if not kept_rows:
        raise SystemExit("No train rows satisfied the coverage filter.")

    tmp_dir = output_dir.with_name(
        f"{output_dir.name}.tmp-{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    )
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    write_jsonl(tmp_dir / "train.json", kept_rows)
    shutil.copy2(source_test, tmp_dir / "test.json")

    coverage_records = []
    for row_i, row in enumerate(train_rows):
        stat = stat_by_i[row_i]
        coverage_records.append(
            {
                "row_i": row_i,
                "idx": row.get("idx"),
                "answer": row.get("answer"),
                "num_samples": stat.get("num_samples"),
                "num_correct": stat.get("num_correct"),
                "kept": row_i in kept_indices,
            }
        )
    write_jsonl(tmp_dir / "coverage_records.jsonl", coverage_records)

    num_correct_hist = Counter(int(s.get("num_correct", 0)) for s in stats_rows)
    summary = {
        "source_dataset": args.source_dataset,
        "output_dataset": args.output_dataset,
        "coverage_stats": str(stats_path),
        "min_correct": args.min_correct,
        "source_train_rows": len(train_rows),
        "kept_train_rows": len(kept_rows),
        "dropped_train_rows": len(dropped_rows),
        "kept_fraction": len(kept_rows) / len(train_rows),
        "test_rows_copied": len(test_rows),
        "source_answer_counts": count_answers(train_rows),
        "kept_answer_counts": count_answers(kept_rows),
        "dropped_answer_counts": count_answers(dropped_rows),
        "num_correct_histogram": {str(k): v for k, v in sorted(num_correct_hist.items())},
    }
    with (tmp_dir / "rft_coverage_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    manifest = {
        "transform": "rft_covered_train_subset",
        "summary_file": "rft_coverage_summary.json",
        **summary,
    }
    with (tmp_dir / ".transform_manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)

    if not args.skip_preprocess:
        sys.path.insert(0, str(PROJECT_ROOT))
        from data.preprocess import run_proprocessing

        run_proprocessing(str(tmp_dir))
        (tmp_dir / ".choices_raw_ready").touch()

    if output_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"{output_dir} already exists; pass --overwrite")
        shutil.rmtree(output_dir)
    tmp_dir.replace(output_dir)

    print(json.dumps(summary, indent=2))
    print(f"Wrote RFT-covered dataset to {output_dir}")


def main() -> None:
    build_dataset(parse_args())


if __name__ == "__main__":
    main()
