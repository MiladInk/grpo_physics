#!/usr/bin/env python3
"""Plot bias-curve training curves over RL steps from Slurm logs."""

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
OUT = "bias_curve_timeseries.png"
BIAS_ORDER = [25, 30, 35, 45, 65]
COLORS = {
    25: "#1f77b4",
    30: "#2ca02c",
    35: "#ff7f0e",
    45: "#d62728",
    65: "#9467bd",
}


def clean_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def extract_float(line: str, key: str) -> float | None:
    match = re.search(re.escape(key) + r":(?:np\.float64\()?([-+0-9.eE]+)", line)
    return float(match.group(1)) if match else None


def extract_step(line: str) -> int | None:
    match = re.search(r"step:(\d+)\s+-", line)
    return int(match.group(1)) if match else None


def parse_logs() -> dict[int, dict[int, list[dict[str, float | int]]]]:
    data: dict[int, dict[int, list[dict[str, float | int]]]] = defaultdict(lambda: defaultdict(list))
    for log_path in sorted(glob.glob(LOG_GLOB)):
        name = os.path.basename(log_path)
        match = re.search(r"chemistry_A(\d+).*seed(\d+)-(\d+)\.out", name)
        if not match:
            continue
        pct, seed, _job_id = match.groups()
        pct_i = int(pct)
        seed_i = int(seed)

        with open(log_path, errors="ignore") as handle:
            for raw_line in handle:
                if "step:" not in raw_line:
                    continue
                line = clean_ansi(raw_line)
                step = extract_step(line)
                if step is None:
                    continue

                row: dict[str, float | int] = {"step": step}
                train_acc = extract_float(line, "critic/rewards/mean")
                train_a = extract_float(line, "train/choice_dist/A")
                val_acc = extract_float(line, "val-sampled-core/sciknoweval/acc/mean@4")
                if val_acc is None:
                    val_acc = extract_float(line, "val-sampled-aux/sciknoweval/acc/mean@4")
                val_a = extract_float(line, "val-sampled-aux/choice_dist/A")

                if train_acc is not None:
                    row["train_acc"] = train_acc
                if train_a is not None:
                    row["train_a"] = train_a
                if val_acc is not None:
                    row["val_acc"] = val_acc
                if val_a is not None:
                    row["val_a"] = val_a

                if len(row) > 1:
                    data[pct_i][seed_i].append(row)
    return data


def aggregate(
    data: dict[int, dict[int, list[dict[str, float | int]]]],
    pct: int,
    metric: str,
) -> tuple[list[int], list[float], list[float], list[float]]:
    by_step: dict[int, list[float]] = defaultdict(list)
    for rows in data.get(pct, {}).values():
        for row in rows:
            if metric in row:
                by_step[int(row["step"])].append(float(row[metric]))

    steps = sorted(by_step)
    means = [sum(by_step[s]) / len(by_step[s]) for s in steps]
    lows = [min(by_step[s]) for s in steps]
    highs = [max(by_step[s]) for s in steps]
    return steps, means, lows, highs


def plot_metric(ax, data, metric: str, title: str, ylabel: str) -> None:
    for pct in BIAS_ORDER:
        steps, means, lows, highs = aggregate(data, pct, metric)
        if not steps:
            continue
        color = COLORS[pct]
        ax.plot(steps, means, color=color, linewidth=2.0, label=f"A{pct}")
        if any(lo != hi for lo, hi in zip(lows, highs)):
            ax.fill_between(steps, lows, highs, color=color, alpha=0.12, linewidth=0)

    ax.set_title(title)
    ax.set_xlabel("RL step")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.02)
    ax.grid(True, color="#dddddd", linewidth=0.8)


def main() -> None:
    data = parse_logs()
    if not data:
        raise SystemExit("No bias-curve log data found")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    plot_metric(axes[0, 0], data, "train_acc", "Train Accuracy", "reward / accuracy")
    plot_metric(axes[0, 1], data, "train_a", "Train A Fraction", "fraction A")
    plot_metric(axes[1, 0], data, "val_acc", "Sampled Validation Accuracy", "mean@4 accuracy")
    plot_metric(axes[1, 1], data, "val_a", "Sampled Validation A Fraction", "fraction A")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle("Chemistry Bias Curve Over RL Steps", fontsize=15, y=1.02)
    fig.savefig(OUT, dpi=180, bbox_inches="tight")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
