#!/usr/bin/env python3
"""Plot judge score, validation accuracy, and training reward from a Slurm log."""

from __future__ import annotations

import argparse
import glob
import math
import os
import re
from pathlib import Path


DEFAULT_LOG_PATTERN = "~/scratch/slurm_logs/*judge*.out"
DEFAULT_OUT = "judge_val_train_timeseries.png"

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
STEP_RE = re.compile(r"step:(\d+)\s+-")
NUMBER_RE = r"([-+]?(?:nan|inf|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?))"


def clean_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def extract_step(line: str) -> int | None:
    match = STEP_RE.search(line)
    return int(match.group(1)) if match else None


def extract_float(line: str, key: str) -> float | None:
    match = re.search(re.escape(key) + r":(?:np\.\w+\()?" + NUMBER_RE, line)
    if not match:
        return None
    value = float(match.group(1))
    return value if math.isfinite(value) else None


def find_latest_log(pattern: str) -> Path:
    paths = [Path(path) for path in glob.glob(os.path.expanduser(pattern))]
    if not paths:
        raise SystemExit(f"No log matched pattern: {pattern}")
    return max(paths, key=lambda path: path.stat().st_mtime)


def parse_log(log_path: Path) -> dict[str, dict[int, float]]:
    metrics = {
        "judge_score_mean": "judge_filter/score_mean",
        "judge_score_p25": "judge_filter/score_p25",
        "judge_score_p50": "judge_filter/score_p50",
        "judge_drop_frac": "judge_filter/drop_frac",
        "val_sampled_acc": "val-sampled-core/sciknoweval/acc/mean@4",
        "val_sampled_maj_acc": "val-sampled-core/sciknoweval/acc/maj@4/mean",
        "val_greedy_acc": "val-greedy-core/sciknoweval/acc/mean@1",
        "train_reward": "critic/rewards/mean",
        "train_reward_before_filter": "judge_filter/reward_before_mean",
        "train_reward_after_filter": "judge_filter/reward_after_mean",
    }

    series: dict[str, dict[int, float]] = {name: {} for name in metrics}
    with log_path.open(errors="ignore") as handle:
        for raw_line in handle:
            if "step:" not in raw_line:
                continue
            line = clean_ansi(raw_line)
            step = extract_step(line)
            if step is None:
                continue
            for name, key in metrics.items():
                value = extract_float(line, key)
                if value is not None:
                    series[name][step] = value
    return series


def sorted_xy(points: dict[int, float]) -> tuple[list[int], list[float]]:
    steps = sorted(points)
    return steps, [points[step] for step in steps]


def import_pyplot():
    try:
        import matplotlib
    except ModuleNotFoundError as exc:
        raise SystemExit("matplotlib is required; run inside the training env or install matplotlib") from exc

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_line(ax, points: dict[int, float], label: str, **kwargs) -> bool:
    if not points:
        return False
    steps, values = sorted_xy(points)
    ax.plot(steps, values, label=label, **kwargs)
    return True


def mark_empty(ax, message: str) -> None:
    ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center", color="#666666")


def make_plot(
    series: dict[str, dict[int, float]],
    log_path: Path,
    out_path: Path,
    title: str | None,
    threshold: float | None,
) -> None:
    plt = import_pyplot()
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, constrained_layout=True)

    ax = axes[0]
    plotted = False
    plotted |= plot_line(ax, series["judge_score_mean"], "score mean", color="#1f77b4", linewidth=2.0)
    plotted |= plot_line(ax, series["judge_score_p25"], "score p25", color="#8ecae6", linewidth=1.4, linestyle="--")
    plotted |= plot_line(ax, series["judge_score_p50"], "score p50", color="#023047", linewidth=1.4, linestyle=":")
    if threshold is not None:
        ax.axhline(threshold, color="#999999", linewidth=1.0, linestyle="-.", label=f"threshold {threshold:g}")
    if not plotted:
        mark_empty(ax, "No judge_filter score metrics found")
    ax.set_title("Judge Score")
    ax.set_ylabel("score (0-10)")
    ax.set_ylim(0, 10.5)
    ax.grid(True, color="#dddddd", linewidth=0.8)
    ax.legend(loc="best", frameon=False)

    ax = axes[1]
    plotted = False
    plotted |= plot_line(ax, series["val_sampled_acc"], "sampled mean@4", color="#2ca02c", linewidth=2.0)
    plotted |= plot_line(ax, series["val_sampled_maj_acc"], "sampled maj@4", color="#98df8a", linewidth=1.5, linestyle="--")
    plotted |= plot_line(ax, series["val_greedy_acc"], "greedy mean@1", color="#006d2c", linewidth=1.5, linestyle=":")
    if not plotted:
        mark_empty(ax, "No validation accuracy metrics found")
    ax.set_title("Validation Accuracy")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.02)
    ax.grid(True, color="#dddddd", linewidth=0.8)
    ax.legend(loc="best", frameon=False)

    ax = axes[2]
    plotted = False
    plotted |= plot_line(ax, series["train_reward"], "critic/rewards/mean", color="#d62728", linewidth=2.0)
    plotted |= plot_line(
        ax,
        series["train_reward_before_filter"],
        "judge pre-filter reward",
        color="#ff9896",
        linewidth=1.4,
        linestyle="--",
    )
    plotted |= plot_line(
        ax,
        series["train_reward_after_filter"],
        "judge post-filter reward",
        color="#8c564b",
        linewidth=1.4,
        linestyle=":",
    )
    if not plotted:
        mark_empty(ax, "No training reward metrics found")
    ax.set_title("Training Reward")
    ax.set_xlabel("RL step")
    ax.set_ylabel("reward")
    ax.set_ylim(0, 1.02)
    ax.grid(True, color="#dddddd", linewidth=0.8)
    ax.legend(loc="best", frameon=False)

    fig.suptitle(title or log_path.name, fontsize=14)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")


def print_summary(series: dict[str, dict[int, float]], log_path: Path, out_path: Path) -> None:
    print(f"Read {log_path}")
    for name in ("judge_score_mean", "val_sampled_acc", "val_greedy_acc", "train_reward"):
        points = series[name]
        if not points:
            print(f"{name}: no points")
            continue
        step = max(points)
        print(f"{name}: {len(points)} points, latest step {step}, value {points[step]:.4f}")
    print(f"Wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, help="Slurm stdout log to parse.")
    parser.add_argument(
        "--pattern",
        default=DEFAULT_LOG_PATTERN,
        help="Glob used to pick the newest log when --log is omitted.",
    )
    parser.add_argument("--out", type=Path, default=Path(DEFAULT_OUT), help="Output PNG path.")
    parser.add_argument("--title", help="Figure title. Defaults to the log filename.")
    parser.add_argument("--threshold", type=float, help="Optional judge threshold line, e.g. 5.")
    args = parser.parse_args()

    log_path = args.log.expanduser() if args.log else find_latest_log(args.pattern)
    out_path = args.out.expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    series = parse_log(log_path)
    make_plot(series, log_path, out_path, args.title, args.threshold)
    print_summary(series, log_path, out_path)


if __name__ == "__main__":
    main()
