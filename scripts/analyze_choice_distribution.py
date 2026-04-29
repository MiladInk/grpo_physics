#!/usr/bin/env python3
"""
Analyze the distribution of correct answers (A/B/C/D) in SciKnowEval datasets.
Reports per-n-choice breakdown and overall, for both train and test splits.
"""
import json
from collections import defaultdict
from pathlib import Path

DATASETS_ROOT = Path(__file__).parent.parent / "ourdatasets" / "sciknoweval"
SUBSETS = ["biology", "chemistry", "material", "physics"]
SPLITS = ["train", "test"]
ALL_CHOICES = list("ABCDE")


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def count_choices(record):
    """Return number of choices in this item (ignores null entries)."""
    cr = record.get("choices_raw")
    if cr:
        n = sum(1 for v in cr.values() if v is not None)
        if n > 0:
            return n
    # Fall back: parse from prompt
    prompt = record.get("prompt", "")
    count = 0
    for ch in ALL_CHOICES:
        if f"\n{ch}:" in prompt or f"\n{ch} " in prompt:
            count += 1
    return count if count > 0 else None


def analyze_split(records):
    """
    Returns:
        total: int
        by_n: dict n -> dict letter -> count
        overall: dict letter -> count
    """
    by_n = defaultdict(lambda: defaultdict(int))
    overall = defaultdict(int)
    skipped = 0
    for rec in records:
        answer = rec.get("answer", "").strip().upper()
        if not answer or answer not in ALL_CHOICES:
            skipped += 1
            continue
        n = count_choices(rec)
        if n is None:
            skipped += 1
            continue
        by_n[n][answer] += 1
        overall[answer] += 1
    return len(records) - skipped, by_n, overall


def fmt_row(cells, widths):
    return "  ".join(str(c).ljust(w) for c, w in zip(cells, widths))


def print_table(subset, split, total, by_n, overall):
    print(f"\n{'='*70}")
    print(f"  {subset.upper()} — {split}   (n={total} data points)")
    print(f"{'='*70}")

    choices_header = ["A", "B", "C", "D", "E"]
    col_headers = ["#-choice", "count"] + choices_header + ["% bias"]
    widths = [9, 7] + [6] * len(choices_header) + [8]

    print(fmt_row(col_headers, widths))
    print("-" * 70)

    n_vals = sorted(by_n.keys())
    for n in n_vals:
        d = by_n[n]
        subtotal = sum(d.values())
        row_choices = [d.get(ch, 0) for ch in choices_header]
        max_frac = max(row_choices) / subtotal if subtotal else 0
        uniform_frac = 1.0 / n
        bias_pct = (max_frac - uniform_frac) * 100
        cells = [f"{n}-choice", subtotal] + row_choices + [f"{bias_pct:+.1f}%"]
        print(fmt_row(cells, widths))

    print("-" * 70)
    ov_total = sum(overall.values())
    ov_choices = [overall.get(ch, 0) for ch in choices_header]
    max_frac_ov = max(ov_choices) / ov_total if ov_total else 0
    # For overall bias, compare against uniform over all n-choice mixes
    # (just use raw max deviation from mean)
    mean_ov = ov_total / max(1, sum(1 for v in ov_choices if v > 0))
    bias_ov = (max(ov_choices) - mean_ov) / ov_total * 100
    cells = ["OVERALL", ov_total] + ov_choices + [f"{bias_ov:+.1f}%"]
    print(fmt_row(cells, widths))


def main():
    for subset in SUBSETS:
        for split in SPLITS:
            path = DATASETS_ROOT / subset / f"{split}.json"
            if not path.exists():
                print(f"[MISSING] {path}")
                continue
            records = load_jsonl(path)
            total, by_n, overall = analyze_split(records)
            print_table(subset, split, total, by_n, overall)

    # Summary table: data point counts
    print(f"\n{'='*70}")
    print("  SUMMARY: data point counts per dataset / split")
    print(f"{'='*70}")
    widths = [12, 8, 8]
    print(fmt_row(["Dataset", "train", "test"], widths))
    print("-" * 32)
    for subset in SUBSETS:
        counts = []
        for split in SPLITS:
            path = DATASETS_ROOT / subset / f"{split}.json"
            if path.exists():
                records = load_jsonl(path)
                total, _, _ = analyze_split(records)
                counts.append(total)
            else:
                counts.append("N/A")
        print(fmt_row([subset] + counts, widths))


if __name__ == "__main__":
    main()
