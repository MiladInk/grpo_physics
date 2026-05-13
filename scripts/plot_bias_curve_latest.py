#!/usr/bin/env python3
"""Plot latest bias-curve train/validation metrics from Slurm logs."""

from __future__ import annotations

import glob
import os
import re
from collections import defaultdict

import matplotlib.pyplot as plt


SCRATCH = os.path.expanduser("~/scratch")
LOG_GLOB = os.path.join(
    SCRATCH,
    "slurm_logs",
    "sciknoweval-chemistry_A*__val_chemistry_uniform-biascurve-seed*-94078*.out",
)
OUT = "bias_curve_latest.png"


def clean_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def extract_float(line: str, key: str) -> float | None:
    match = re.search(re.escape(key) + r":(?:np\.float64\()?([-+0-9.eE]+)", line)
    return float(match.group(1)) if match else None


def extract_step(line: str) -> int | None:
    match = re.search(r"step:(\d+)\s+-", line)
    return int(match.group(1)) if match else None


def parse_logs() -> list[dict[str, float | int]]:
    rows = []
    for log_path in sorted(glob.glob(LOG_GLOB)):
        name = os.path.basename(log_path)
        match = re.search(r"chemistry_A(\d+).*seed(\d+)-(\d+)\.out", name)
        if not match:
            continue
        pct, seed, job_id = match.groups()
        latest_train = None
        latest_sampled = None

        with open(log_path, errors="ignore") as handle:
            for raw_line in handle:
                if "step:" not in raw_line:
                    continue
                line = clean_ansi(raw_line)
                step = extract_step(line)
                if step is None:
                    continue

                train_acc = extract_float(line, "critic/rewards/mean")
                train_a = extract_float(line, "train/choice_dist/A")
                if train_acc is not None and train_a is not None:
                    latest_train = (step, train_acc, train_a)

                val_acc = extract_float(line, "val-sampled-core/sciknoweval/acc/mean@4")
                if val_acc is None:
                    val_acc = extract_float(line, "val-sampled-aux/sciknoweval/acc/mean@4")
                val_a = extract_float(line, "val-sampled-aux/choice_dist/A")
                if val_acc is not None and val_a is not None:
                    latest_sampled = (step, val_acc, val_a)

        if latest_train is None or latest_sampled is None:
            continue

        train_step, train_acc, train_a = latest_train
        val_step, val_acc, val_a = latest_sampled
        rows.append(
            {
                "pct": int(pct),
                "seed": int(seed),
                "job_id": int(job_id),
                "train_step": train_step,
                "val_step": val_step,
                "train_acc": train_acc,
                "train_a": train_a,
                "val_acc": val_acc,
                "val_a": val_a,
            }
        )
    return rows


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def plot_metric(ax, rows: list[dict[str, float | int]], key: str, title: str, ylabel: str) -> None:
    grouped = defaultdict(list)
    for row in rows:
        grouped[int(row["pct"])].append(float(row[key]))

    xs = sorted(grouped)
    ys = [mean(grouped[x]) for x in xs]
    ax.plot(xs, ys, color="#1f77b4", marker="o", linewidth=2.0, label="mean")

    for row in rows:
        ax.scatter(
            int(row["pct"]),
            float(row[key]),
            color="#333333",
            alpha=0.72,
            s=34,
            zorder=3,
        )

    ax.set_title(title)
    ax.set_xlabel("Training A-answer rate (%)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(xs)
    ax.set_ylim(0, 1.02)
    ax.grid(True, color="#dddddd", linewidth=0.8)


def main() -> None:
    rows = parse_logs()
    if not rows:
        raise SystemExit("No complete bias-curve rows found")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    plot_metric(axes[0, 0], rows, "train_acc", "Train Accuracy", "reward / accuracy")
    plot_metric(axes[0, 1], rows, "train_a", "Train A Fraction", "fraction A")
    plot_metric(axes[1, 0], rows, "val_acc", "Sampled Validation Accuracy", "mean@4 accuracy")
    plot_metric(axes[1, 1], rows, "val_a", "Sampled Validation A Fraction", "fraction A")

    fig.suptitle("Chemistry Bias Curve: Latest Per-Seed Metrics", fontsize=15)
    fig.savefig(OUT, dpi=180)
    print(f"Wrote {OUT} with {len(rows)} runs")


if __name__ == "__main__":
    main()
