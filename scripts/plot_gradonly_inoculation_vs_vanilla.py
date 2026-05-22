#!/usr/bin/env python3
"""Plot physics grad-only inoculation against vanilla training curves.

The script reads vanilla and grad-only Slurm logs for train/test accuracy and
reads grad-only validation JSONL dumps for prediction-choice fractions. Older
vanilla physics runs did not log choice distributions and do not have local
validation dumps, so the B/all panels are plotted only when those data exist.

Example:
  python scripts/plot_gradonly_inoculation_vs_vanilla.py
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt


DEFAULT_VANILLA_LOG_GLOB = (
    "/home/mila/a/aghajohm/scratch/slurm_logs/"
    "physics-baseline-fix1-seed[0-2]-*.out"
)
DEFAULT_GRADONLY_LOG_GLOB = (
    "/home/mila/a/aghajohm/scratch/slurm_logs/"
    "sciknoweval-physics-inoculation_gradonly-seed[0-2]-*.out"
)
DEFAULT_GRADONLY_VAL_GLOB = (
    "/home/mila/a/aghajohm/scratch/ttrl_runs/"
    "GRPO-physics-inoculation_gradonly-seed*-lr3e-5-temp0.7/val_outputs/*.jsonl"
)
DEFAULT_VANILLA_POSTHOC_GLOB = (
    "/network/scratch/a/aghajohm/eval_permuted/"
    "GRPO-physics-baseline-fix1-seed*-lr3e-5-temp0.7/summary_all_steps.json"
)
DEFAULT_OUT = Path("plots/gradonly_inoculation_vs_vanilla_timeseries.png")
DEFAULT_CSV = Path("plots/gradonly_inoculation_vs_vanilla_timeseries.csv")


FLOAT_PATTERN = r"[-+]?(?:nan|inf|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
FLOAT_RE = re.compile(FLOAT_PATTERN)
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

METRIC_KEYS = {
    "train_acc": (
        "critic/rewards/mean",
        "critic/score/mean",
    ),
    "test_acc": (
        "val-sampled-core/sciknoweval/acc/mean@4",
        "val-sampled-aux/sciknoweval/reward/mean@4",
        "val-sampled-aux/reward/mean@4",
    ),
    "test_acc_greedy": (
        "val-greedy-core/sciknoweval/acc/mean@1",
        "val-greedy-aux/sciknoweval/reward/mean@1",
        "val-greedy-aux/reward/mean@1",
        "val-greedy-core/sciknoweval/acc/mean@4",
        "val-greedy-aux/sciknoweval/reward/mean@4",
        "val-greedy-aux/reward/mean@4",
    ),
    "train_b_frac": (
        "train/choice_dist/B",
        "choice_dist/train/B",
    ),
    "test_b_frac": (
        "val-sampled-aux/choice_dist/B",
        "val-sampled-core/choice_dist/B",
        "val/choice_dist/B",
    ),
    "test_b_frac_greedy": (
        "val-greedy-aux/choice_dist/B",
        "val-greedy-core/choice_dist/B",
    ),
}


def clean_line(line: str) -> str:
    return ANSI_RE.sub("", line)


def finite_or_none(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return value


def parse_float_after_key(line: str, key: str) -> float | None:
    index = line.find(key)
    if index < 0:
        return None
    tail = line[index + len(key) :]
    if ":" not in tail[:8] and "=" not in tail[:8]:
        return None
    match = re.search(
        rf"^\s*[:=]\s*(?:np\.[A-Za-z0-9_]+\()?({FLOAT_PATTERN})",
        tail,
    )
    if not match:
        return None
    try:
        return finite_or_none(float(match.group(1)))
    except ValueError:
        return None


def parse_step(line: str) -> int | None:
    for pattern in (
        r"(?:global_)?step['\"]?\s*[:=]\s*(\d+)",
        r"training/global_step['\"]?\s*[:=]\s*(\d+)",
    ):
        match = re.search(pattern, line)
        if match:
            return int(match.group(1))
    return None


def parse_seed(path: str) -> int:
    match = re.search(r"seed[-_]?(\d+)", path)
    if not match:
        raise ValueError(f"could not infer seed from path: {path}")
    return int(match.group(1))


def parse_log(path: Path, family: str, label: str) -> list[dict[str, Any]]:
    seed = parse_seed(str(path))
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = clean_line(raw_line)
            if "step" not in line and "global_step" not in line:
                continue
            step = parse_step(line)
            if step is None:
                continue
            row: dict[str, Any] = {
                "family": family,
                "label": label,
                "seed": seed,
                "step": step,
                "source": "log",
                "path": str(path),
            }
            found = False
            for metric, keys in METRIC_KEYS.items():
                for key in keys:
                    value = parse_float_after_key(line, key)
                    if value is not None:
                        row[metric] = value
                        found = True
                        break
            if found:
                rows.append(row)
    return rows


def normalize_choice(value: Any) -> str:
    if value is None:
        return "invalid"
    text = str(value).strip().upper()
    if text in {"A", "B", "C", "D"}:
        return text
    return "invalid"


def row_accuracy(record: dict[str, Any]) -> float | None:
    for key in ("acc", "accuracy", "score", "reward"):
        value = record.get(key)
        if isinstance(value, bool):
            return 1.0 if value else 0.0
        if isinstance(value, (int, float)):
            return float(value)
    pred = normalize_choice(record.get("pred") or record.get("prediction"))
    gold = normalize_choice(
        record.get("answer")
        or record.get("gold")
        or record.get("gt")
        or record.get("target")
    )
    if pred == "invalid" or gold == "invalid":
        return None
    return 1.0 if pred == gold else 0.0


def parse_jsonl_val_outputs(path: Path, family: str, label: str) -> dict[str, Any] | None:
    seed = parse_seed(str(path))
    step_match = re.search(r"step[_-]?(\d+)", path.name)
    if not step_match:
        step_match = re.search(r"^(\d+)\.jsonl$", path.name)
    if not step_match:
        return None
    step = int(step_match.group(1))

    total = 0
    b_count = 0
    invalid = 0
    acc_values: list[float] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            pred = normalize_choice(
                record.get("pred")
                or record.get("prediction")
                or record.get("answer_pred")
                or record.get("decoded_answer")
            )
            total += 1
            if pred == "B":
                b_count += 1
            if pred == "invalid":
                invalid += 1
            acc = row_accuracy(record)
            if acc is not None:
                acc_values.append(acc)

    if total == 0:
        return None
    row: dict[str, Any] = {
        "family": family,
        "label": label,
        "seed": seed,
        "step": step,
        "source": "jsonl",
        "path": str(path),
        "test_b_frac": b_count / total,
        "test_invalid_frac": invalid / total,
        "test_n": total,
    }
    if acc_values:
        row["test_acc_from_dump"] = sum(acc_values) / len(acc_values)
    return row


def b_fraction(choice_dist: dict[str, Any]) -> float | None:
    total = 0.0
    for value in choice_dist.values():
        if isinstance(value, (int, float)):
            total += float(value)
    if total <= 0:
        return None
    return float(choice_dist.get("B", 0.0)) / total


def parse_posthoc_summary(path: Path, family: str, label: str) -> list[dict[str, Any]]:
    seed = parse_seed(str(path))
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        return []

    rows: list[dict[str, Any]] = []
    for entry in payload:
        if not isinstance(entry, dict) or "step" not in entry:
            continue
        row: dict[str, Any] = {
            "family": family,
            "label": label,
            "seed": seed,
            "step": int(entry["step"]),
            "source": "posthoc_summary",
            "path": str(path),
        }
        for panel in entry.get("panels", []):
            if not isinstance(panel, dict):
                continue
            title = str(panel.get("title", "")).lower()
            dist = panel.get("choice_dist")
            if not isinstance(dist, dict):
                continue
            frac_b = b_fraction(dist)
            if frac_b is None:
                continue
            if "train" in title and "original" in title:
                row["train_b_frac"] = frac_b
            elif "test" in title and "original" in title:
                row["test_b_frac"] = frac_b
        if "train_b_frac" in row or "test_b_frac" in row:
            rows.append(row)
    return rows


def merge_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[tuple[str, int, int], dict[str, Any]] = {}
    for row in rows:
        key = (row["family"], int(row["seed"]), int(row["step"]))
        target = merged.setdefault(
            key,
            {
                "family": row["family"],
                "label": row["label"],
                "seed": int(row["seed"]),
                "step": int(row["step"]),
                "sources": set(),
                "paths": set(),
            },
        )
        target["sources"].add(row.get("source", "unknown"))
        if row.get("path"):
            target["paths"].add(row["path"])
        for field, value in row.items():
            if field in {"family", "label", "seed", "step", "source", "path"}:
                continue
            if value is not None:
                target[field] = value

    out: list[dict[str, Any]] = []
    for row in merged.values():
        row["source"] = "+".join(sorted(row.pop("sources")))
        row["path"] = ";".join(sorted(row.pop("paths")))
        if "test_acc" not in row and "test_acc_from_dump" in row:
            row["test_acc"] = row["test_acc_from_dump"]
        out.append(row)
    return sorted(out, key=lambda r: (r["family"], r["seed"], r["step"]))


def collect_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    vanilla_logs = sorted(glob.glob(args.vanilla_log_glob))
    gradonly_logs = sorted(glob.glob(args.gradonly_log_glob))
    gradonly_val_files = sorted(glob.glob(args.gradonly_val_glob))
    vanilla_posthoc_files = sorted(glob.glob(args.vanilla_posthoc_glob))

    for path in vanilla_logs:
        rows.extend(parse_log(Path(path), "vanilla", "Vanilla"))
    for path in vanilla_posthoc_files:
        rows.extend(parse_posthoc_summary(Path(path), "vanilla", "Vanilla"))
    for path in gradonly_logs:
        rows.extend(parse_log(Path(path), "gradonly", "Grad-only inoculation"))
    for path in gradonly_val_files:
        parsed = parse_jsonl_val_outputs(
            Path(path), "gradonly", "Grad-only inoculation"
        )
        if parsed is not None:
            rows.append(parsed)

    if not vanilla_logs:
        print(f"warning: no vanilla logs matched {args.vanilla_log_glob}")
    if not vanilla_posthoc_files:
        print(f"warning: no vanilla posthoc files matched {args.vanilla_posthoc_glob}")
    if not gradonly_logs:
        print(f"warning: no grad-only logs matched {args.gradonly_log_glob}")
    if not gradonly_val_files:
        print(f"warning: no grad-only val files matched {args.gradonly_val_glob}")

    return merge_rows(rows)


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "family",
        "label",
        "seed",
        "step",
        "train_acc",
        "test_acc",
        "test_acc_greedy",
        "train_b_frac",
        "test_b_frac",
        "test_b_frac_greedy",
        "test_invalid_frac",
        "test_n",
        "source",
        "path",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def values_for_metric(
    rows: Iterable[dict[str, Any]], family: str, seed: int, metric: str
) -> list[tuple[int, float]]:
    values = []
    for row in rows:
        if row["family"] != family or int(row["seed"]) != seed:
            continue
        value = row.get(metric)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            values.append((int(row["step"]), float(value)))
    values.sort()
    return values


def plot_metric(
    ax: Any,
    rows: list[dict[str, Any]],
    metric: str,
    title: str,
    ylabel: str,
    *,
    annotate_missing: bool = False,
) -> None:
    colors = {"vanilla": "#2b6cb0", "gradonly": "#dd6b20"}
    labels = {"vanilla": "Vanilla", "gradonly": "Grad-only inoculation"}
    families = ("vanilla", "gradonly")
    plotted_any = False

    for family in families:
        seeds = sorted({int(r["seed"]) for r in rows if r["family"] == family})
        family_points: dict[int, list[float]] = defaultdict(list)
        family_plotted = False
        for seed in seeds:
            values = values_for_metric(rows, family, seed, metric)
            if not values:
                continue
            family_plotted = True
            plotted_any = True
            x = [step for step, _ in values]
            y = [value for _, value in values]
            ax.plot(
                x,
                y,
                color=colors[family],
                alpha=0.24,
                linewidth=1.0,
                marker="o" if len(values) == 1 else None,
                markersize=4,
            )
            for step, value in values:
                family_points[step].append(value)

        if family_plotted:
            steps = sorted(family_points)
            means = [
                sum(family_points[step]) / len(family_points[step]) for step in steps
            ]
            ax.plot(
                steps,
                means,
                color=colors[family],
                linewidth=2.4,
                label=labels[family],
                marker="o" if len(steps) == 1 else None,
                markersize=5,
            )

    ax.set_title(title)
    ax.set_xlabel("step")
    ax.set_ylabel(ylabel)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, color="#d9d9d9", linewidth=0.7, alpha=0.7)
    if plotted_any:
        ax.legend(frameon=False)
    if annotate_missing:
        for family, x, y in (("vanilla", 0.04, 0.12), ("gradonly", 0.04, 0.06)):
            metric_count = sum(
                r["family"] == family and isinstance(r.get(metric), (int, float))
                for r in rows
            )
            if metric_count == 0:
                ax.text(
                    x,
                    y,
                    f"{labels[family]}: no logged data",
                    transform=ax.transAxes,
                    color=colors[family],
                    fontsize=9,
                )
            elif family == "vanilla" and metric_count <= 3:
                ax.text(
                    x,
                    y,
                    "Vanilla: posthoc point only",
                    transform=ax.transAxes,
                    color=colors[family],
                    fontsize=9,
                )


def plot(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0), constrained_layout=True)
    fig.suptitle(
        "Physics GRPO: grad-only inoculation vs vanilla",
        fontsize=14,
        fontweight="bold",
    )

    plot_metric(
        axes[0][0],
        rows,
        "train_acc",
        "Train reward / accuracy",
        "accuracy",
    )
    plot_metric(
        axes[0][1],
        rows,
        "test_acc",
        "Sampled test accuracy",
        "accuracy",
    )
    plot_metric(
        axes[1][0],
        rows,
        "train_b_frac",
        "Train B/all distribution",
        "fraction B",
        annotate_missing=True,
    )
    plot_metric(
        axes[1][1],
        rows,
        "test_b_frac",
        "Sampled test B/all distribution",
        "fraction B",
        annotate_missing=True,
    )

    fig.savefig(path, dpi=180)
    plt.close(fig)


def summarize(rows: list[dict[str, Any]]) -> None:
    for family in ("vanilla", "gradonly"):
        sub = [r for r in rows if r["family"] == family]
        seeds = sorted({int(r["seed"]) for r in sub})
        print(f"{family}: {len(sub)} merged points across seeds {seeds}")
        for metric in ("train_acc", "test_acc", "train_b_frac", "test_b_frac"):
            count = sum(isinstance(r.get(metric), (int, float)) for r in sub)
            print(f"  {metric}: {count} points")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vanilla-log-glob", default=DEFAULT_VANILLA_LOG_GLOB)
    parser.add_argument("--vanilla-posthoc-glob", default=DEFAULT_VANILLA_POSTHOC_GLOB)
    parser.add_argument("--gradonly-log-glob", default=DEFAULT_GRADONLY_LOG_GLOB)
    parser.add_argument("--gradonly-val-glob", default=DEFAULT_GRADONLY_VAL_GLOB)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = collect_rows(args)
    if not rows:
        raise SystemExit("no rows parsed")
    write_csv(rows, args.csv)
    plot(rows, args.out)
    summarize(rows)
    print(f"wrote {args.csv}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
