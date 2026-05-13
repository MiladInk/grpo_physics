#!/usr/bin/env python3
"""Plot train reward, test reward, and actor entropy from one Slurm-log family.

Defaults target the answer-only-to-reasoning warm-start chemistry run:
`sciknoweval-chemistry-ao2reason_s1step1320-seed[0-2]-95238*.out`.
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable


DEFAULT_LOG_GLOB = "~/scratch/slurm_logs/sciknoweval-chemistry-ao2reason_s1step1320-seed[0-2]-95238*.out"
DEFAULT_OUT = Path("ao2reason_s1step1320_train_test_entropy.png")
DEFAULT_CSV = Path("ao2reason_s1step1320_train_test_entropy.csv")

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
STEP_RE = re.compile(r"\bstep:(\d+)\s+-")
NUMBER_RE = r"([-+]?(?:nan|inf|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?))"

METRICS = {
    "train_reward": (
        "Train Reward",
        "reward",
        ("critic/rewards/mean", "critic/score/mean"),
        (0.0, 1.02),
    ),
    "test_sampled": (
        "Test Reward",
        "reward",
        (
            "val-sampled-core/sciknoweval/reward/mean@4",
            "val-sampled-core/sciknoweval/acc/mean@4",
            "val-sampled-aux/sciknoweval/reward/mean@4",
            "val-sampled-aux/sciknoweval/acc/mean@4",
            "val-sampled-aux/sciknoweval/score/mean@4",
        ),
        (0.0, 1.02),
    ),
    "test_greedy": (
        "Greedy Test Reward",
        "reward",
        (
            "val-greedy-core/sciknoweval/reward/mean@1",
            "val-greedy-core/sciknoweval/acc/mean@1",
            "val-greedy-aux/sciknoweval/reward/mean@1",
            "val-greedy-aux/sciknoweval/acc/mean@1",
            "val-greedy-aux/sciknoweval/score/mean@1",
        ),
        (0.0, 1.02),
    ),
    "entropy": ("Actor Entropy", "nats/token", ("actor/entropy",), None),
}


def clean_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def extract_float(line: str, key: str) -> float | None:
    match = re.search(re.escape(key) + r":(?:np\.\w+\()?" + NUMBER_RE, line)
    if not match:
        return None
    value = float(match.group(1))
    return value if math.isfinite(value) else None


def extract_step(line: str) -> int | None:
    global_step = extract_float(line, "training/global_step")
    if global_step is not None:
        return int(global_step)
    match = STEP_RE.search(line)
    return int(match.group(1)) if match else None


def first_metric(line: str, keys: Iterable[str]) -> float | None:
    for key in keys:
        value = extract_float(line, key)
        if value is not None:
            return value
    return None


def parse_seed_job(path: Path) -> tuple[int, int]:
    name = path.name
    seed_match = re.search(r"(?:seed-|seed)(\d+)", name)
    job_match = re.search(r"-(\d+)\.out$", name)
    seed = int(seed_match.group(1)) if seed_match else -1
    job = int(job_match.group(1)) if job_match else -1
    return seed, job


def parse_log(path: Path) -> list[dict[str, float | int | str]]:
    seed, job = parse_seed_job(path)
    rows: list[dict[str, float | int | str]] = []
    with path.open(errors="ignore") as handle:
        for raw_line in handle:
            if "step:" not in raw_line and "training/global_step" not in raw_line:
                continue
            line = clean_ansi(raw_line)
            step = extract_step(line)
            if step is None:
                continue

            row: dict[str, float | int | str] = {
                "seed": seed,
                "job_id": job,
                "step": step,
                "path": str(path),
            }
            for metric, (_title, _ylabel, keys, _ylim) in METRICS.items():
                value = first_metric(line, keys)
                if value is not None:
                    row[metric] = value
            if any(metric in row for metric in METRICS):
                rows.append(row)
    return rows


def merge_rows(rows: Iterable[dict[str, float | int | str]]) -> list[dict[str, float | int | str]]:
    merged: dict[tuple[int, int], dict[str, float | int | str]] = {}
    for row in rows:
        key = (int(row["seed"]), int(row["step"]))
        old = merged.get(key)
        if old is None or int(row["job_id"]) >= int(old["job_id"]):
            if old is None or int(row["job_id"]) > int(old["job_id"]):
                merged[key] = dict(row)
                continue
            old.update(row)
    return sorted(merged.values(), key=lambda row: (int(row["seed"]), int(row["step"])))


def read_rows(log_glob: str) -> list[dict[str, float | int | str]]:
    paths = [Path(path) for path in sorted(glob.glob(os.path.expanduser(log_glob)))]
    if not paths:
        raise SystemExit(f"No logs matched: {log_glob}")
    rows: list[dict[str, float | int | str]] = []
    for path in paths:
        rows.extend(parse_log(path))
    return merge_rows(rows)


def import_pyplot():
    try:
        import matplotlib
    except ModuleNotFoundError as exc:
        raise SystemExit("matplotlib is required; run inside the training env or install matplotlib") from exc
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def points_by_seed(rows: list[dict[str, float | int | str]], metric: str) -> dict[int, list[tuple[int, float]]]:
    out: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for row in rows:
        if metric not in row:
            continue
        out[int(row["seed"])].append((int(row["step"]), float(row[metric])))
    for points in out.values():
        points.sort()
    return dict(out)


def mean_by_step(seed_points: dict[int, list[tuple[int, float]]]) -> tuple[list[int], list[float], list[float]]:
    values_by_step: dict[int, list[float]] = defaultdict(list)
    for points in seed_points.values():
        for step, value in points:
            values_by_step[step].append(value)
    steps = sorted(values_by_step)
    means: list[float] = []
    stds: list[float] = []
    for step in steps:
        values = values_by_step[step]
        mean = sum(values) / len(values)
        means.append(mean)
        if len(values) > 1:
            stds.append(math.sqrt(sum((value - mean) ** 2 for value in values) / len(values)))
        else:
            stds.append(0.0)
    return steps, means, stds


def plot_metric(ax, rows: list[dict[str, float | int | str]], metric: str, title: str, ylabel: str, ylim) -> None:
    seed_points = points_by_seed(rows, metric)
    if not seed_points:
        ax.text(0.5, 0.5, f"No {metric} found", transform=ax.transAxes, ha="center", va="center", color="#666666")
    else:
        for seed, points in sorted(seed_points.items()):
            steps = [step for step, _value in points]
            values = [value for _step, value in points]
            ax.plot(steps, values, linewidth=1.0, alpha=0.35, label=f"seed {seed}")
        if len(seed_points) > 1:
            steps, means, stds = mean_by_step(seed_points)
            ax.plot(steps, means, color="#111111", linewidth=2.2, label="mean")
            if any(stds):
                lower = [mean - std for mean, std in zip(means, stds)]
                upper = [mean + std for mean, std in zip(means, stds)]
                ax.fill_between(steps, lower, upper, color="#111111", alpha=0.10, linewidth=0)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(True, color="#dddddd", linewidth=0.8)
    ax.legend(loc="best", frameon=False)


def make_plot(rows: list[dict[str, float | int | str]], out_path: Path, title: str) -> None:
    plt = import_pyplot()
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True, constrained_layout=True)

    plot_metric(axes[0], rows, "train_reward", "Train Reward", "reward", (0.0, 1.02))

    plot_metric(axes[1], rows, "test_sampled", "Test Reward", "reward", (0.0, 1.02))
    greedy = points_by_seed(rows, "test_greedy")
    for seed, points in sorted(greedy.items()):
        steps = [step for step, _value in points]
        values = [value for _step, value in points]
        axes[1].plot(steps, values, linewidth=1.0, alpha=0.45, linestyle="--", label=f"seed {seed} greedy")
    if greedy:
        axes[1].legend(loc="best", frameon=False)

    plot_metric(axes[2], rows, "entropy", "Actor Entropy", "nats/token", None)
    axes[2].set_xlabel("RL step")

    fig.suptitle(title, fontsize=14)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")


def write_csv(rows: list[dict[str, float | int | str]], out_path: Path) -> None:
    fields = ["seed", "job_id", "step", "train_reward", "test_sampled", "test_greedy", "entropy", "path"]
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def summarize(rows: list[dict[str, float | int | str]]) -> None:
    for metric in ("train_reward", "test_sampled", "test_greedy", "entropy"):
        points = [(int(row["seed"]), int(row["step"]), float(row[metric])) for row in rows if metric in row]
        if not points:
            print(f"{metric}: no points")
            continue
        latest_by_seed = {}
        for seed, step, value in points:
            if seed not in latest_by_seed or step > latest_by_seed[seed][0]:
                latest_by_seed[seed] = (step, value)
        best_seed, best_step, best_value = max(points, key=lambda item: item[2])
        latest_text = ", ".join(
            f"seed{seed} step{step}={value:.4f}" for seed, (step, value) in sorted(latest_by_seed.items())
        )
        print(f"{metric}: {len(points)} points; latest {latest_text}; best seed{best_seed} step{best_step}={best_value:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-glob", default=DEFAULT_LOG_GLOB, help="Slurm .out glob to parse.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output PNG path.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Output CSV path.")
    parser.add_argument("--title", default="ao2reason_s1step1320: train/test reward and actor entropy")
    parser.add_argument("--csv-only", action="store_true", help="Only write the parsed metric CSV; do not require matplotlib.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_rows(args.log_glob)
    if not rows:
        raise SystemExit(f"No metric rows found in logs matched by: {args.log_glob}")
    write_csv(rows, args.csv)
    print(f"Wrote {args.csv}")
    if not args.csv_only:
        make_plot(rows, args.out, args.title)
        print(f"Wrote {args.out}")
    summarize(rows)


if __name__ == "__main__":
    main()
