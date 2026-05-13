#!/usr/bin/env python3
"""Plot biology randalpha against matched biology baselines from Slurm logs.

The default comparison is:

- bio-base: vanilla biology GRPO, seeds 0-2
- bio-acrossepoch-fix8: fixed biology GRPO with ABCD across-epoch choice permutation, seeds 0-2
- randalpha: biology GRPO with across-epoch permutation and random E-Z display labels, seeds 0-2

The script parses trainer metrics printed to Slurm .out logs and writes:

- a 2x2 PNG: train reward, sampled validation reward, response length, entropy
- a tidy CSV with one row per run/step
- a hyperparameter CSV parsed from each run's Hydra command line

It also warns when core hyperparameters differ across families.
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt


SCRATCH = Path(os.path.expanduser("~/scratch"))
DEFAULT_OUT = Path("randalpha_vs_bio_baselines_curves.png")
DEFAULT_CSV = Path("randalpha_vs_bio_baselines_curves.csv")
DEFAULT_HPARAMS_CSV = Path("randalpha_vs_bio_baselines_hparams.csv")


@dataclass(frozen=True)
class RunFamily:
    key: str
    label: str
    color: str
    log_glob: str


DEFAULT_FAMILIES = (
    RunFamily(
        key="bio_base",
        label="Bio base",
        color="#1f77b4",
        log_glob=str(SCRATCH / "slurm_logs" / "bio-seed-[0-2]-*.out"),
    ),
    RunFamily(
        key="bio_acrossepoch",
        label="Bio ABCD across-epoch fix8",
        color="#2ca02c",
        log_glob=str(SCRATCH / "slurm_logs" / "bio-acrossepoch-fix8-seed[0-2]-*.out"),
    ),
    RunFamily(
        key="randalpha",
        label="Bio randalpha",
        color="#d62728",
        log_glob=str(SCRATCH / "slurm_logs" / "sciknoweval-biology-randalpha-seed[0-2]-940786*.out"),
    ),
)


METRICS = {
    "train_reward": (
        "Train Reward",
        "reward",
        ("critic/rewards/mean", "critic/score/mean"),
    ),
    "val_reward": (
        "Sampled Validation Reward",
        "mean@4 reward",
        (
            "val-sampled-aux/sciknoweval/reward/mean@4",
            "val-sampled-core/sciknoweval/reward/mean@4",
            "val-sampled-core/sciknoweval/acc/mean@4",
            "val-sampled-aux/sciknoweval/acc/mean@4",
        ),
    ),
    "output_length": (
        "Train Output Length",
        "tokens",
        ("response_length/mean", "response_length_non_aborted/mean"),
    ),
    "entropy": ("Actor Entropy", "nats/token", ("actor/entropy",)),
}


CORE_HPARAM_KEYS = (
    "data.train_batch_size",
    "actor_rollout_ref.rollout.n",
    "actor_rollout_ref.actor.optim.lr",
    "actor_rollout_ref.rollout.temperature",
    "actor_rollout_ref.actor.ppo_mini_batch_size",
    "actor_rollout_ref.model.path",
    "actor_rollout_ref.model.lora_rank",
    "actor_rollout_ref.model.lora_alpha",
)

INTERVENTION_KEYS = (
    "actor_rollout_ref.rollout.choice_permutation",
    "actor_rollout_ref.rollout.choice_permutation_mode",
    "actor_rollout_ref.rollout.choice_label_mode",
)


def clean_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def parse_seed_and_job(path: str) -> tuple[int | None, int | None]:
    name = os.path.basename(path)
    seed_match = re.search(r"(?:seed-|seed)(\d+)", name)
    job_match = re.search(r"-(\d+)\.out$", name)
    seed = int(seed_match.group(1)) if seed_match else None
    job_id = int(job_match.group(1)) if job_match else None
    return seed, job_id


def extract_step(line: str) -> int | None:
    match = re.search(r"\bstep:(\d+)\s+-", line)
    return int(match.group(1)) if match else None


def extract_float(line: str, key: str) -> float | None:
    pattern = re.escape(key) + r":(?:np\.(?:float64|float32|int64|int32)\()?([-+0-9.eE]+)"
    match = re.search(pattern, line)
    return float(match.group(1)) if match else None


def first_metric(line: str, keys: tuple[str, ...]) -> float | None:
    for key in keys:
        value = extract_float(line, key)
        if value is not None:
            return value
    return None


def parse_args_line(path: str) -> str:
    with open(path, errors="ignore") as handle:
        for raw_line in handle:
            line = clean_ansi(raw_line)
            if "Arguments:" in line:
                return line.split("Arguments:", 1)[1].strip()
    return ""


def parse_hparams(path: str, family: RunFamily) -> dict[str, str | int]:
    seed, job_id = parse_seed_and_job(path)
    args_line = parse_args_line(path)
    row: dict[str, str | int] = {
        "family": family.key,
        "label": family.label,
        "seed": seed if seed is not None else -1,
        "job_id": job_id if job_id is not None else -1,
        "log_path": path,
    }

    for token in args_line.split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        if key in CORE_HPARAM_KEYS or key in INTERVENTION_KEYS:
            row[key] = value

    # Older baseline launchers omit default false/canonical overrides.
    row.setdefault("actor_rollout_ref.rollout.choice_permutation", "False")
    row.setdefault("actor_rollout_ref.rollout.choice_permutation_mode", "within_group")
    row.setdefault("actor_rollout_ref.rollout.choice_label_mode", "canonical")
    return row


def parse_log(path: str, family: RunFamily) -> list[dict[str, float | int | str]]:
    seed, job_id = parse_seed_and_job(path)
    rows: list[dict[str, float | int | str]] = []

    with open(path, errors="ignore") as handle:
        for raw_line in handle:
            if "step:" not in raw_line:
                continue

            line = clean_ansi(raw_line)
            step = extract_step(line)
            if step is None:
                continue

            row: dict[str, float | int | str] = {
                "family": family.key,
                "label": family.label,
                "seed": seed if seed is not None else -1,
                "job_id": job_id if job_id is not None else -1,
                "step": step,
                "log_path": path,
            }
            for metric, (_title, _ylabel, keys) in METRICS.items():
                value = first_metric(line, keys)
                if value is not None:
                    row[metric] = value

            if any(metric in row for metric in METRICS):
                rows.append(row)

    return rows


def dedupe_rows(rows: list[dict[str, float | int | str]]) -> list[dict[str, float | int | str]]:
    """Keep one row per family/seed/step, preferring the latest Slurm job id."""
    latest: dict[tuple[str, int, int], dict[str, float | int | str]] = {}
    for row in rows:
        key = (str(row["family"]), int(row["seed"]), int(row["step"]))
        old = latest.get(key)
        if old is None or int(row["job_id"]) >= int(old["job_id"]):
            latest[key] = row
    return sorted(latest.values(), key=lambda row: (str(row["family"]), int(row["seed"]), int(row["step"])))


def dedupe_hparams(rows: list[dict[str, str | int]]) -> list[dict[str, str | int]]:
    latest: dict[tuple[str, int], dict[str, str | int]] = {}
    for row in rows:
        key = (str(row["family"]), int(row["seed"]))
        old = latest.get(key)
        if old is None or int(row["job_id"]) >= int(old["job_id"]):
            latest[key] = row
    return sorted(latest.values(), key=lambda row: (str(row["family"]), int(row["seed"])))


def parse_all(families: tuple[RunFamily, ...]) -> tuple[list[dict[str, float | int | str]], list[dict[str, str | int]]]:
    metric_rows: list[dict[str, float | int | str]] = []
    hparam_rows: list[dict[str, str | int]] = []
    for family in families:
        paths = sorted(glob.glob(family.log_glob))
        if not paths:
            print(f"warning: no logs found for {family.label}: {family.log_glob}")
        for path in paths:
            metric_rows.extend(parse_log(path, family))
            hparam_rows.append(parse_hparams(path, family))
    return dedupe_rows(metric_rows), dedupe_hparams(hparam_rows)


def write_csv(rows: list[dict[str, float | int | str]], out_path: Path) -> None:
    fields = ["family", "label", "seed", "job_id", "step", *METRICS, "log_path"]
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def write_hparams_csv(rows: list[dict[str, str | int]], out_path: Path) -> None:
    fields = ["family", "label", "seed", "job_id", *CORE_HPARAM_KEYS, *INTERVENTION_KEYS, "log_path"]
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def warn_on_hparam_mismatch(rows: list[dict[str, str | int]]) -> None:
    for key in CORE_HPARAM_KEYS:
        values = sorted({str(row.get(key, "")) for row in rows})
        if len(values) > 1:
            print(f"warning: core hyperparameter mismatch for {key}: {values}")
    print("Core hyperparameter check complete.")


def aggregate(rows: list[dict[str, float | int | str]], family_key: str, metric: str) -> tuple[list[int], list[float], list[float]]:
    by_step: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        if row.get("family") != family_key or metric not in row:
            continue
        by_step[int(row["step"])].append(float(row[metric]))

    steps = sorted(by_step)
    means = [sum(by_step[step]) / len(by_step[step]) for step in steps]
    stds = []
    for step in steps:
        values = by_step[step]
        mean = sum(values) / len(values)
        var = sum((value - mean) ** 2 for value in values) / len(values)
        stds.append(math.sqrt(var))
    return steps, means, stds


def plot_seed_traces(ax, rows, family: RunFamily, metric: str) -> None:
    by_seed: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for row in rows:
        if row.get("family") == family.key and metric in row:
            by_seed[int(row["seed"])].append((int(row["step"]), float(row[metric])))

    for _seed, points in sorted(by_seed.items()):
        points = sorted(points)
        ax.plot(
            [step for step, _value in points],
            [value for _step, value in points],
            color=family.color,
            alpha=0.22,
            linewidth=0.9,
        )


def plot_metric(ax, rows, families: tuple[RunFamily, ...], metric: str) -> None:
    title, ylabel, _keys = METRICS[metric]
    for family in families:
        plot_seed_traces(ax, rows, family, metric)
        steps, means, stds = aggregate(rows, family.key, metric)
        if not steps:
            continue

        lows = [mean - std for mean, std in zip(means, stds)]
        highs = [mean + std for mean, std in zip(means, stds)]
        ax.plot(steps, means, color=family.color, linewidth=2.1, label=family.label)
        if any(std > 0 for std in stds):
            ax.fill_between(steps, lows, highs, color=family.color, alpha=0.12, linewidth=0)

    ax.set_title(title)
    ax.set_xlabel("RL step")
    ax.set_ylabel(ylabel)
    ax.grid(True, color="#dddddd", linewidth=0.8)


def make_plot(rows: list[dict[str, float | int | str]], families: tuple[RunFamily, ...], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True)
    for ax, metric in zip(axes.ravel(), METRICS):
        plot_metric(ax, rows, families, metric)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Biology Randalpha vs Biology Baselines", fontsize=15, y=1.03)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(labels),
        frameon=False,
        bbox_to_anchor=(0.5, 0.985),
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output PNG path")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="output metric CSV path")
    parser.add_argument("--hparams-csv", type=Path, default=DEFAULT_HPARAMS_CSV, help="output hyperparameter CSV path")
    parser.add_argument("--bio-base-glob", default=DEFAULT_FAMILIES[0].log_glob, help="Slurm .out glob for bio-base runs")
    parser.add_argument(
        "--bio-acrossepoch-glob",
        default=DEFAULT_FAMILIES[1].log_glob,
        help="Slurm .out glob for ABCD across-epoch biology runs",
    )
    parser.add_argument("--randalpha-glob", default=DEFAULT_FAMILIES[2].log_glob, help="Slurm .out glob for randalpha runs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    families = (
        RunFamily("bio_base", "Bio base", "#1f77b4", args.bio_base_glob),
        RunFamily("bio_acrossepoch", "Bio ABCD across-epoch fix8", "#2ca02c", args.bio_acrossepoch_glob),
        RunFamily("randalpha", "Bio randalpha", "#d62728", args.randalpha_glob),
    )
    metric_rows, hparam_rows = parse_all(families)
    if not metric_rows:
        raise SystemExit("No metrics found in the requested logs")

    warn_on_hparam_mismatch(hparam_rows)
    write_csv(metric_rows, args.csv)
    write_hparams_csv(hparam_rows, args.hparams_csv)
    make_plot(metric_rows, families, args.out)
    print(f"Wrote {args.out}")
    print(f"Wrote {args.csv} ({len(metric_rows)} rows)")
    print(f"Wrote {args.hparams_csv} ({len(hparam_rows)} runs)")


if __name__ == "__main__":
    main()
