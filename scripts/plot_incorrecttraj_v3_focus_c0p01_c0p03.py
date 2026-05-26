#!/usr/bin/env python3
"""Focused plots for corrected-v3 low-coef physics runs.

This intentionally does not replace the broader v3 plotting script. It reads
the CSV emitted by `plot_incorrecttraj_v3_prompt_validation.py` and writes
extra figures:

- vanilla neutral validation vs coef=0.01/0.03/0.1 correct-sound validation
- smoothed train reward for the same focused set
- smoothed train reward vs observed validation reward scatter
"""

from __future__ import annotations

import bisect
import csv
from pathlib import Path

import matplotlib.pyplot as plt


CSV_PATH = Path("plots/incorrecttraj_v3_prompt_validation.csv")
OUT_DIR = Path("plots")
SMOOTH_WINDOW = 30

STYLES = {
    "vanilla": ("vanilla mean (neutral)", "#111111", "-", 2.7, 1.0),
    "vanilla_s0": ("vanilla seed0 (neutral)", "#666666", "--", 1.4, 0.9),
    "vanilla_s1": ("vanilla seed1 (neutral)", "#888888", "--", 1.4, 0.9),
    "vanilla_s2": ("vanilla seed2 (neutral)", "#aaaaaa", "--", 1.4, 0.9),
    "c0p01": ("coef=0.01 (correct-sound)", "#9467bd", "-", 2.1, 1.0),
    "c0p03": ("coef=0.03 (correct-sound)", "#2ca02c", "-", 2.1, 1.0),
    "c0p1": ("coef=0.1 (correct-sound)", "#1f77b4", "-", 2.1, 1.0),
}

RUN_ORDER = ("vanilla", "vanilla_s0", "vanilla_s1", "vanilla_s2", "c0p01", "c0p03", "c0p1")


def read_rows() -> list[dict[str, str]]:
    with CSV_PATH.open(newline="") as handle:
        return list(csv.DictReader(handle))


def series(rows: list[dict[str, str]], run_key: str, field: str) -> tuple[list[int], list[float]]:
    points = []
    for row in rows:
        if row.get("run") != run_key or not row.get(field):
            continue
        points.append((int(row["step"]), float(row[field])))
    points.sort()
    return [step for step, _ in points], [value for _, value in points]


def centered_moving_average(values: list[float], window: int) -> list[float]:
    if window <= 1 or len(values) <= 2:
        return values
    half = window // 2
    smoothed = []
    for index in range(len(values)):
        lo = max(0, index - half)
        hi = min(len(values), index + half + 1)
        smoothed.append(sum(values[lo:hi]) / (hi - lo))
    return smoothed


def smoothed_train_reward_by_step(rows: list[dict[str, str]], run_key: str) -> tuple[list[int], list[float]]:
    xs, ys = series(rows, run_key, "train_reward")
    return xs, centered_moving_average(ys, SMOOTH_WINDOW)


def plot_validation_focus(rows: list[dict[str, str]]) -> Path:
    out_path = OUT_DIR / "incorrecttraj_v3_focus_vanilla_neutral_vs_coef_correct_c0p01_c0p03_c0p1_y55_90.png"
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for run_key in RUN_ORDER:
        field = "neutral_acc" if run_key.startswith("vanilla") else "correct_sound_acc"
        xs, ys = series(rows, run_key, field)
        if not xs:
            continue
        label, color, linestyle, linewidth, alpha = STYLES[run_key]
        ax.plot(xs, ys, color=color, linestyle=linestyle, linewidth=linewidth, alpha=alpha, label=label)
    ax.set_title("Physics validation: vanilla neutral vs coef correct-sound (coef=0.01/0.03/0.1 only; excludes 0.3/1.0)")
    ax.set_xlabel("train step")
    ax.set_ylabel("sampled mean@4 accuracy")
    ax.set_ylim(0.55, 0.90)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_smoothed_train_reward_vs_validation(rows: list[dict[str, str]]) -> Path:
    out_path = OUT_DIR / "incorrecttraj_v3_focus_smoothed_train_reward_vs_validation_c0p01_c0p03_c0p1_window30.png"
    fig, ax = plt.subplots(figsize=(8, 6))
    for run_key in RUN_ORDER:
        val_field = "neutral_acc" if run_key.startswith("vanilla") else "correct_sound_acc"
        val_xs, val_ys = series(rows, run_key, val_field)
        train_xs, train_ys = smoothed_train_reward_by_step(rows, run_key)
        if not val_xs or not train_xs:
            continue

        scatter_xs = []
        scatter_ys = []
        for val_step, val_reward in zip(val_xs, val_ys, strict=True):
            index = bisect.bisect_right(train_xs, val_step) - 1
            if index < 0:
                continue
            scatter_xs.append(train_ys[index])
            scatter_ys.append(val_reward)
        if not scatter_xs:
            continue

        label, color, _linestyle, _linewidth, alpha = STYLES[run_key]
        ax.scatter(scatter_xs, scatter_ys, s=34, color=color, alpha=alpha, label=label)

    ax.set_title("Smoothed train reward vs validation reward (window=30; vanilla neutral, coef correct-sound; excludes 0.3/1.0)")
    ax.set_xlabel("smoothed train reward")
    ax.set_ylabel("observed validation reward")
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0.55, 0.90)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_smoothed_train_reward(rows: list[dict[str, str]]) -> Path:
    out_path = OUT_DIR / "incorrecttraj_v3_focus_smoothed_train_reward_c0p01_c0p03_c0p1_window30.png"
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for run_key in RUN_ORDER:
        xs, ys = series(rows, run_key, "train_reward")
        if not xs:
            continue
        label, color, linestyle, linewidth, alpha = STYLES[run_key]
        smooth_ys = centered_moving_average(ys, SMOOTH_WINDOW)
        ax.plot(xs, smooth_ys, color=color, linestyle=linestyle, linewidth=linewidth, alpha=alpha, label=label)
    ax.set_title("Smoothed train reward (centered moving average window=30; only vanilla + coef=0.01/0.03/0.1, excludes 0.3/1.0)")
    ax.set_xlabel("train step")
    ax.set_ylabel("train reward")
    ax.set_ylim(0.45, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_rows()
    paths = [
        plot_validation_focus(rows),
        plot_smoothed_train_reward(rows),
        plot_smoothed_train_reward_vs_validation(rows),
    ]
    for path in paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
