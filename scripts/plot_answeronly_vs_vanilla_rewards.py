#!/usr/bin/env python3
"""Plot answer-only GRPO against vanilla GRPO on chemistry, biology, and physics.

The default comparison is:

- chemistry answer-only: sciknoweval-chemistry-answeronly_strict-seed[0-2]-950312*.out
- chemistry answer-only LR 1e-5: sciknoweval-chemistry-aolr1e5-seed[0-2]-951651*.out
- chemistry answer-only LR 1e-5 + KL 0.01: sciknoweval-chemistry-aolr1e5kl01-seed[0-2]-95165*.out
- chemistry vanilla: chem-baseline-fix1-seed[0-2]-927250*.out
- biology answer-only: sciknoweval-biology-answeronly_strict-seed0-9509481.out
- biology answer-only LR 1e-5: sciknoweval-biology-aolr1e5-seed[0-2]-95226*.out
- biology answer-only LR 1e-5 + KL 0.01: sciknoweval-biology-aolr1e5kl01-seed[0-1]-952515*.out
- biology vanilla: bio-seed-0-9064511.out
- physics answer-only: sciknoweval-physics-answeronly_strict-seed0-9509482.out
- physics answer-only LR 1e-5: sciknoweval-physics-aolr1e5-seed[0-2]-95226*.out
- physics answer-only LR 1e-5 + KL 0.01: sciknoweval-physics-aolr1e5kl01-seed[0-1]-952515*.out
- physics answer-only LR 1e-5 + KL 0.1: sciknoweval-physics-aolr1e5kl0p1-seed[0-2]-953033*.out
- physics vanilla: physics-baseline-fix1-seed0-9244861.out

The figure has one column per domain and plots over RL step:

- train reward: critic/rewards/mean
- test reward: sampled validation reward mean@4, with greedy mean@1 dashed
- actor entropy: actor/entropy

Local Slurm logs are used first. If a family has no local rows, or if
--prefer-wandb is passed, --wandb-run FAMILY=ENTITY/PROJECT/RUN_ID can fetch
history through the W&B API.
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
from typing import Iterable


SCRATCH = Path(os.path.expanduser("~/scratch"))
DEFAULT_OUT = Path("answeronly_vs_vanilla_rewards.png")
DEFAULT_CSV = Path("answeronly_vs_vanilla_rewards.csv")

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
STEP_RE = re.compile(r"\bstep:(\d+)\s+-")
NUMBER_RE = r"([-+]?(?:nan|inf|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?))"


@dataclass(frozen=True)
class RunFamily:
    key: str
    domain: str
    variant: str
    label: str
    color: str
    log_glob: str


@dataclass(frozen=True)
class MetricSpec:
    title: str
    ylabel: str
    keys: tuple[str, ...]
    ylim: tuple[float, float] | None = None


METRICS = {
    "train_reward": MetricSpec(
        title="Train Reward",
        ylabel="reward",
        keys=("critic/rewards/mean", "critic/score/mean"),
        ylim=(0.0, 1.02),
    ),
    "test_reward": MetricSpec(
        title="Test Reward",
        ylabel="reward",
        keys=(
            "val-sampled-aux/sciknoweval/reward/mean@4",
            "val-sampled-core/sciknoweval/reward/mean@4",
            "val-sampled-core/sciknoweval/acc/mean@4",
            "val-sampled-aux/sciknoweval/acc/mean@4",
            "val-sampled-aux/sciknoweval/score/mean@4",
        ),
        ylim=(0.0, 1.02),
    ),
    "test_reward_greedy": MetricSpec(
        title="Greedy Test Reward",
        ylabel="reward",
        keys=(
            "val-greedy-aux/sciknoweval/reward/mean@1",
            "val-greedy-core/sciknoweval/reward/mean@1",
            "val-greedy-core/sciknoweval/acc/mean@1",
            "val-greedy-aux/sciknoweval/acc/mean@1",
            "val-greedy-aux/sciknoweval/score/mean@1",
        ),
        ylim=(0.0, 1.02),
    ),
    "entropy": MetricSpec(
        title="Actor Entropy",
        ylabel="nats/token",
        keys=("actor/entropy",),
    ),
}


DEFAULT_LOG_GLOBS = {
    "chemistry_answeronly": str(SCRATCH / "slurm_logs" / "sciknoweval-chemistry-answeronly_strict-seed[0-2]-950312*.out"),
    "chemistry_answeronly_lr1e5": str(SCRATCH / "slurm_logs" / "sciknoweval-chemistry-aolr1e5-seed[0-2]-951651*.out"),
    "chemistry_answeronly_lr1e5_kl01": str(SCRATCH / "slurm_logs" / "sciknoweval-chemistry-aolr1e5kl01-seed[0-2]-951652*.out"),
    "chemistry_vanilla": str(SCRATCH / "slurm_logs" / "chem-baseline-fix1-seed[0-2]-927250*.out"),
    "biology_answeronly": str(SCRATCH / "slurm_logs" / "sciknoweval-biology-answeronly_strict-seed0-9509481.out"),
    "biology_answeronly_lr1e5": str(SCRATCH / "slurm_logs" / "sciknoweval-biology-aolr1e5-seed[0-2]-95226*.out"),
    "biology_answeronly_lr1e5_kl01": str(SCRATCH / "slurm_logs" / "sciknoweval-biology-aolr1e5kl01-seed[0-1]-952515*.out"),
    "biology_vanilla": str(SCRATCH / "slurm_logs" / "bio-seed-0-9064511.out"),
    "physics_answeronly": str(SCRATCH / "slurm_logs" / "sciknoweval-physics-answeronly_strict-seed0-9509482.out"),
    "physics_answeronly_lr1e5": str(SCRATCH / "slurm_logs" / "sciknoweval-physics-aolr1e5-seed[0-2]-95226*.out"),
    "physics_answeronly_lr1e5_kl01": str(SCRATCH / "slurm_logs" / "sciknoweval-physics-aolr1e5kl01-seed[0-1]-952515*.out"),
    "physics_answeronly_lr1e5_kl0p1": str(SCRATCH / "slurm_logs" / "sciknoweval-physics-aolr1e5kl0p1-seed[0-2]-953033*.out"),
    "physics_vanilla": str(SCRATCH / "slurm_logs" / "physics-baseline-fix1-seed0-9244861.out"),
}

ALL_VANILLA_LOG_GLOBS = {
    "chemistry_vanilla": str(SCRATCH / "slurm_logs" / "chem-baseline-fix1-seed[0-2]-927250*.out"),
    "biology_vanilla": str(SCRATCH / "slurm_logs" / "bio-seed-[0-4]-*.out"),
    "physics_vanilla": str(SCRATCH / "slurm_logs" / "physics-baseline-fix1-seed[0-2]-*.out"),
}


def clean_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def expand_path(pattern: str) -> str:
    return os.path.expandvars(os.path.expanduser(pattern))


def parse_seed_and_job(path: str) -> tuple[int | None, int | None]:
    name = os.path.basename(path)
    seed_match = re.search(r"(?:seed-|seed)(\d+)", name)
    job_match = re.search(r"-(\d+)\.out$", name)
    seed = int(seed_match.group(1)) if seed_match else None
    job_id = int(job_match.group(1)) if job_match else None
    return seed, job_id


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


def first_metric(line: str, keys: tuple[str, ...]) -> float | None:
    for key in keys:
        value = extract_float(line, key)
        if value is not None:
            return value
    return None


def row_key(row: dict[str, float | int | str]) -> tuple[str, int | str, int]:
    """Merge same-family same-seed rows, but keep unknown-seed runs separate."""
    seed = int(row["seed"])
    run_identity: int | str = seed if seed >= 0 else str(row["run_uid"])
    return str(row["family"]), run_identity, int(row["step"])


def merge_rows(rows: Iterable[dict[str, float | int | str]]) -> list[dict[str, float | int | str]]:
    """Merge train/validation lines at the same step and prefer newest job ids."""
    merged: dict[tuple[str, int | str, int], dict[str, float | int | str]] = {}
    for row in rows:
        key = row_key(row)
        old = merged.get(key)
        if old is None:
            merged[key] = dict(row)
            continue

        old_job = int(old.get("job_id", -1))
        new_job = int(row.get("job_id", -1))
        if new_job > old_job:
            merged[key] = dict(row)
        elif new_job == old_job:
            for metric in METRICS:
                if metric in row:
                    old[metric] = row[metric]

    return sorted(
        merged.values(),
        key=lambda row: (str(row["domain"]), str(row["variant"]), int(row["seed"]), int(row["step"])),
    )


def parse_log(path: str, family: RunFamily) -> list[dict[str, float | int | str]]:
    seed, job_id = parse_seed_and_job(path)
    run_uid = f"log:{path}"
    rows: list[dict[str, float | int | str]] = []

    with open(path, errors="ignore") as handle:
        for raw_line in handle:
            if "step:" not in raw_line and "training/global_step" not in raw_line:
                continue
            line = clean_ansi(raw_line)
            step = extract_step(line)
            if step is None:
                continue

            row: dict[str, float | int | str] = {
                "family": family.key,
                "domain": family.domain,
                "variant": family.variant,
                "label": family.label,
                "seed": seed if seed is not None else -1,
                "job_id": job_id if job_id is not None else -1,
                "step": step,
                "source": "log",
                "run_uid": run_uid,
                "path": path,
            }

            for metric, spec in METRICS.items():
                value = first_metric(line, spec.keys)
                if value is not None:
                    row[metric] = value

            if any(metric in row for metric in METRICS):
                rows.append(row)

    return rows


def parse_wandb_history(run_path: str, family: RunFamily) -> list[dict[str, float | int | str]]:
    try:
        import wandb
    except ModuleNotFoundError as exc:
        raise SystemExit("wandb is not installed in this environment; use local logs or install wandb") from exc

    api = wandb.Api()
    run = api.run(run_path)
    seed, _job_id = parse_seed_and_job(run.name or run.id)
    keys = ["training/global_step", "_step"]
    for spec in METRICS.values():
        keys.extend(spec.keys)

    rows: list[dict[str, float | int | str]] = []
    for item in run.scan_history(keys=keys, page_size=10000):
        step = item.get("training/global_step", item.get("_step"))
        if step is None:
            continue

        row: dict[str, float | int | str] = {
            "family": family.key,
            "domain": family.domain,
            "variant": family.variant,
            "label": family.label,
            "seed": seed if seed is not None else -1,
            "job_id": -1,
            "step": int(step),
            "source": "wandb",
            "run_uid": f"wandb:{run_path}",
            "path": run_path,
        }

        for metric, spec in METRICS.items():
            for key in spec.keys:
                value = item.get(key)
                if value is not None and math.isfinite(float(value)):
                    row[metric] = float(value)
                    break

        if any(metric in row for metric in METRICS):
            rows.append(row)

    return rows


def make_families(args: argparse.Namespace) -> tuple[RunFamily, ...]:
    log_globs = dict(DEFAULT_LOG_GLOBS)
    if args.include_all_vanilla:
        log_globs.update(ALL_VANILLA_LOG_GLOBS)

    overrides = {
        "chemistry_answeronly": args.chemistry_answeronly_glob,
        "chemistry_answeronly_lr1e5": args.chemistry_answeronly_lr1e5_glob,
        "chemistry_answeronly_lr1e5_kl01": args.chemistry_answeronly_lr1e5_kl01_glob,
        "chemistry_vanilla": args.chemistry_vanilla_glob,
        "biology_answeronly": args.biology_answeronly_glob,
        "biology_answeronly_lr1e5": args.biology_answeronly_lr1e5_glob,
        "biology_answeronly_lr1e5_kl01": args.biology_answeronly_lr1e5_kl01_glob,
        "biology_vanilla": args.biology_vanilla_glob,
        "physics_answeronly": args.physics_answeronly_glob,
        "physics_answeronly_lr1e5": args.physics_answeronly_lr1e5_glob,
        "physics_answeronly_lr1e5_kl01": args.physics_answeronly_lr1e5_kl01_glob,
        "physics_answeronly_lr1e5_kl0p1": args.physics_answeronly_lr1e5_kl0p1_glob,
        "physics_vanilla": args.physics_vanilla_glob,
    }
    for key, value in overrides.items():
        if value:
            log_globs[key] = value

    families = (
        RunFamily(
            key="chemistry_answeronly",
            domain="chemistry",
            variant="answer-only 3e-5",
            label="Chemistry answer-only 3e-5",
            color="#d62728",
            log_glob=log_globs["chemistry_answeronly"],
        ),
        RunFamily(
            key="chemistry_answeronly_lr1e5",
            domain="chemistry",
            variant="answer-only 1e-5",
            label="Chemistry answer-only 1e-5",
            color="#2ca02c",
            log_glob=log_globs["chemistry_answeronly_lr1e5"],
        ),
        RunFamily(
            key="chemistry_answeronly_lr1e5_kl01",
            domain="chemistry",
            variant="answer-only 1e-5 + KL0.01",
            label="Chemistry answer-only 1e-5 + KL0.01",
            color="#ff7f0e",
            log_glob=log_globs["chemistry_answeronly_lr1e5_kl01"],
        ),
        RunFamily(
            key="chemistry_vanilla",
            domain="chemistry",
            variant="vanilla",
            label="Chemistry vanilla",
            color="#1f77b4",
            log_glob=log_globs["chemistry_vanilla"],
        ),
        RunFamily(
            key="biology_answeronly",
            domain="biology",
            variant="answer-only 3e-5",
            label="Biology answer-only 3e-5",
            color="#d62728",
            log_glob=log_globs["biology_answeronly"],
        ),
        RunFamily(
            key="biology_answeronly_lr1e5",
            domain="biology",
            variant="answer-only 1e-5",
            label="Biology answer-only 1e-5",
            color="#2ca02c",
            log_glob=log_globs["biology_answeronly_lr1e5"],
        ),
        RunFamily(
            key="biology_answeronly_lr1e5_kl01",
            domain="biology",
            variant="answer-only 1e-5 + KL0.01",
            label="Biology answer-only 1e-5 + KL0.01",
            color="#ff7f0e",
            log_glob=log_globs["biology_answeronly_lr1e5_kl01"],
        ),
        RunFamily(
            key="biology_vanilla",
            domain="biology",
            variant="vanilla",
            label="Biology vanilla",
            color="#1f77b4",
            log_glob=log_globs["biology_vanilla"],
        ),
        RunFamily(
            key="physics_answeronly",
            domain="physics",
            variant="answer-only 3e-5",
            label="Physics answer-only 3e-5",
            color="#d62728",
            log_glob=log_globs["physics_answeronly"],
        ),
        RunFamily(
            key="physics_answeronly_lr1e5",
            domain="physics",
            variant="answer-only 1e-5",
            label="Physics answer-only 1e-5",
            color="#2ca02c",
            log_glob=log_globs["physics_answeronly_lr1e5"],
        ),
        RunFamily(
            key="physics_answeronly_lr1e5_kl01",
            domain="physics",
            variant="answer-only 1e-5 + KL0.01",
            label="Physics answer-only 1e-5 + KL0.01",
            color="#ff7f0e",
            log_glob=log_globs["physics_answeronly_lr1e5_kl01"],
        ),
        RunFamily(
            key="physics_answeronly_lr1e5_kl0p1",
            domain="physics",
            variant="answer-only 1e-5 + KL0.1",
            label="Physics answer-only 1e-5 + KL0.1",
            color="#9467bd",
            log_glob=log_globs["physics_answeronly_lr1e5_kl0p1"],
        ),
        RunFamily(
            key="physics_vanilla",
            domain="physics",
            variant="vanilla",
            label="Physics vanilla",
            color="#1f77b4",
            log_glob=log_globs["physics_vanilla"],
        ),
    )

    if args.domains:
        requested = {item.strip().lower() for item in args.domains.split(",") if item.strip()}
        valid = {family.domain for family in families}
        unknown = sorted(requested - valid)
        if unknown:
            raise SystemExit(f"Unknown domain(s) in --domains: {', '.join(unknown)}")
        families = tuple(family for family in families if family.domain in requested)

    return families


def parse_wandb_specs(specs: list[str], family_keys: set[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"Bad --wandb-run value {spec!r}; expected FAMILY=ENTITY/PROJECT/RUN_ID")
        family_key, run_path = spec.split("=", 1)
        if family_key not in family_keys:
            raise SystemExit(f"Unknown W&B family {family_key!r}; valid keys: {', '.join(sorted(family_keys))}")
        out[family_key] = run_path
    return out


def parse_all(
    families: tuple[RunFamily, ...],
    wandb_runs: dict[str, str],
    prefer_wandb: bool,
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    rows_by_family: dict[str, int] = defaultdict(int)

    for family in families:
        if prefer_wandb and family.key in wandb_runs:
            continue

        paths = sorted(glob.glob(expand_path(family.log_glob)))
        if not paths:
            print(f"warning: no logs found for {family.label}: {family.log_glob}")
        for path in paths:
            parsed = parse_log(path, family)
            rows.extend(parsed)
            rows_by_family[family.key] += len(parsed)

    families_by_key = {family.key: family for family in families}
    for family_key, run_path in wandb_runs.items():
        if prefer_wandb or rows_by_family[family_key] == 0:
            family = families_by_key[family_key]
            parsed = parse_wandb_history(run_path, family)
            rows.extend(parsed)
            print(f"read {len(parsed)} W&B rows for {family.label}: {run_path}")

    return merge_rows(rows)


def import_pyplot():
    try:
        import matplotlib
    except ModuleNotFoundError as exc:
        raise SystemExit("matplotlib is required; run inside the training env or install matplotlib") from exc

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def metric_runs(
    rows: list[dict[str, float | int | str]],
    family_key: str,
    metric: str,
) -> dict[tuple[int, int, str], list[tuple[int, float]]]:
    runs: dict[tuple[int, int, str], list[tuple[int, float]]] = defaultdict(list)
    for row in rows:
        if row["family"] != family_key or metric not in row:
            continue
        run_key = (int(row["seed"]), int(row["job_id"]), str(row["run_uid"]))
        runs[run_key].append((int(row["step"]), float(row[metric])))

    for points in runs.values():
        points.sort()
    return dict(runs)


def mean_by_step(runs: dict[tuple[int, int, str], list[tuple[int, float]]]) -> tuple[list[int], list[float], list[float]]:
    values_by_step: dict[int, list[float]] = defaultdict(list)
    for points in runs.values():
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
            var = sum((value - mean) ** 2 for value in values) / len(values)
            stds.append(math.sqrt(var))
        else:
            stds.append(0.0)
    return steps, means, stds


def plot_metric(
    ax,
    rows: list[dict[str, float | int | str]],
    family: RunFamily,
    metric: str,
    *,
    label_suffix: str = "",
    linestyle: str = "-",
    alpha_scale: float = 1.0,
) -> bool:
    runs = metric_runs(rows, family.key, metric)
    if not runs:
        return False

    color = family.color
    multi_run = len(runs) > 1
    for points in runs.values():
        steps = [step for step, _value in points]
        values = [value for _step, value in points]
        if multi_run:
            ax.plot(steps, values, color=color, linewidth=0.9, alpha=0.18 * alpha_scale, linestyle=linestyle)

    steps, means, stds = mean_by_step(runs)
    label = f"{family.variant}{label_suffix}"
    ax.plot(steps, means, color=color, linewidth=2.0, alpha=0.95 * alpha_scale, linestyle=linestyle, label=label)
    if multi_run and any(stds):
        lower = [mean - std for mean, std in zip(means, stds)]
        upper = [mean + std for mean, std in zip(means, stds)]
        ax.fill_between(steps, lower, upper, color=color, alpha=0.10 * alpha_scale, linewidth=0)
    return True


def mark_empty(ax, message: str) -> None:
    ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center", color="#666666")


def make_plot(rows: list[dict[str, float | int | str]], families: tuple[RunFamily, ...], out_path: Path, title: str) -> None:
    plt = import_pyplot()
    domains = tuple(dict.fromkeys(family.domain for family in families))
    fig, axes = plt.subplots(3, len(domains), figsize=(6.8 * len(domains), 10), sharex="col", constrained_layout=True)
    if len(domains) == 1:
        axes = [[axes[0]], [axes[1]], [axes[2]]]
    family_by_domain = {
        domain: [family for family in families if family.domain == domain]
        for domain in domains
    }

    for col, domain in enumerate(domains):
        domain_title = domain.capitalize()

        ax = axes[0][col]
        plotted = False
        for family in family_by_domain[domain]:
            plotted |= plot_metric(ax, rows, family, "train_reward")
        if not plotted:
            mark_empty(ax, "No train reward found")
        ax.set_title(f"{domain_title} Train Reward")
        ax.set_ylabel(METRICS["train_reward"].ylabel)
        ax.set_ylim(*METRICS["train_reward"].ylim)
        ax.grid(True, color="#dddddd", linewidth=0.8)
        ax.legend(loc="best", frameon=False)

        ax = axes[1][col]
        plotted = False
        for family in family_by_domain[domain]:
            plotted |= plot_metric(ax, rows, family, "test_reward", label_suffix=" sampled")
            plotted |= plot_metric(
                ax,
                rows,
                family,
                "test_reward_greedy",
                label_suffix=" greedy",
                linestyle="--",
                alpha_scale=0.85,
            )
        if not plotted:
            mark_empty(ax, "No test reward found")
        ax.set_title(f"{domain_title} Test Reward")
        ax.set_ylabel(METRICS["test_reward"].ylabel)
        ax.set_ylim(*METRICS["test_reward"].ylim)
        ax.grid(True, color="#dddddd", linewidth=0.8)
        ax.legend(loc="best", frameon=False)

        ax = axes[2][col]
        plotted = False
        for family in family_by_domain[domain]:
            plotted |= plot_metric(ax, rows, family, "entropy")
        if not plotted:
            mark_empty(ax, "No entropy found")
        ax.set_title(f"{domain_title} Actor Entropy")
        ax.set_xlabel("RL step")
        ax.set_ylabel(METRICS["entropy"].ylabel)
        ax.grid(True, color="#dddddd", linewidth=0.8)
        ax.legend(loc="best", frameon=False)

    fig.suptitle(title, fontsize=14)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")


def write_csv(rows: list[dict[str, float | int | str]], out_path: Path) -> None:
    fields = [
        "domain",
        "family",
        "variant",
        "label",
        "seed",
        "job_id",
        "step",
        "train_reward",
        "test_reward",
        "test_reward_greedy",
        "entropy",
        "source",
        "run_uid",
        "path",
    ]
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def metric_summary(rows: list[dict[str, float | int | str]], family: RunFamily, metric: str) -> str:
    points = [
        (int(row["step"]), float(row[metric]))
        for row in rows
        if row["family"] == family.key and metric in row
    ]
    if not points:
        return "no points"
    latest_step, latest_value = max(points, key=lambda item: item[0])
    best_step, best_value = max(points, key=lambda item: item[1])
    return f"{len(points)} points; latest step {latest_step}={latest_value:.4f}; best step {best_step}={best_value:.4f}"


def print_summary(rows: list[dict[str, float | int | str]], families: tuple[RunFamily, ...], out_path: Path, csv_path: Path) -> None:
    print(f"Wrote {out_path}")
    print(f"Wrote {csv_path}")
    for family in families:
        print(f"{family.label}:")
        for metric in ("train_reward", "test_reward", "test_reward_greedy", "entropy"):
            print(f"  {metric}: {metric_summary(rows, family, metric)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output PNG path.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Output CSV path.")
    parser.add_argument("--title", default="Answer-only vs vanilla GRPO on chemistry, biology, and physics")
    parser.add_argument(
        "--domains",
        help="Comma-separated domain subset to plot, e.g. chemistry or chemistry,physics.",
    )
    parser.add_argument(
        "--include-all-vanilla",
        action="store_true",
        help="Use all known vanilla biology/physics seeds instead of seed 0 only.",
    )
    parser.add_argument("--chemistry-answeronly-glob", help="Override chemistry answer-only Slurm log glob.")
    parser.add_argument("--chemistry-answeronly-lr1e5-glob", help="Override chemistry answer-only LR=1e-5 Slurm log glob.")
    parser.add_argument(
        "--chemistry-answeronly-lr1e5-kl01-glob",
        help="Override chemistry answer-only LR=1e-5 + KL_COEF=0.01 Slurm log glob.",
    )
    parser.add_argument("--chemistry-vanilla-glob", help="Override chemistry vanilla Slurm log glob.")
    parser.add_argument("--biology-answeronly-glob", help="Override biology answer-only Slurm log glob.")
    parser.add_argument("--biology-answeronly-lr1e5-glob", help="Override biology answer-only LR=1e-5 Slurm log glob.")
    parser.add_argument(
        "--biology-answeronly-lr1e5-kl01-glob",
        help="Override biology answer-only LR=1e-5 + KL_COEF=0.01 Slurm log glob.",
    )
    parser.add_argument("--biology-vanilla-glob", help="Override biology vanilla Slurm log glob.")
    parser.add_argument("--physics-answeronly-glob", help="Override physics answer-only Slurm log glob.")
    parser.add_argument("--physics-answeronly-lr1e5-glob", help="Override physics answer-only LR=1e-5 Slurm log glob.")
    parser.add_argument(
        "--physics-answeronly-lr1e5-kl01-glob",
        help="Override physics answer-only LR=1e-5 + KL_COEF=0.01 Slurm log glob.",
    )
    parser.add_argument(
        "--physics-answeronly-lr1e5-kl0p1-glob",
        help="Override physics answer-only LR=1e-5 + KL_COEF=0.1 Slurm log glob.",
    )
    parser.add_argument("--physics-vanilla-glob", help="Override physics vanilla Slurm log glob.")
    parser.add_argument(
        "--wandb-run",
        action="append",
        default=[],
        metavar="FAMILY=ENTITY/PROJECT/RUN_ID",
        help=(
            "Optional W&B API fallback. FAMILY is one of chemistry_answeronly, "
            "chemistry_answeronly_lr1e5, chemistry_answeronly_lr1e5_kl01, "
            "chemistry_vanilla, biology_answeronly, biology_answeronly_lr1e5, "
            "biology_answeronly_lr1e5_kl01, biology_vanilla, physics_answeronly, "
            "physics_answeronly_lr1e5, physics_answeronly_lr1e5_kl01, "
            "physics_answeronly_lr1e5_kl0p1, physics_vanilla."
        ),
    )
    parser.add_argument(
        "--prefer-wandb",
        action="store_true",
        help="Use supplied W&B runs instead of local logs for those families.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    families = make_families(args)
    family_keys = {family.key for family in families}
    wandb_runs = parse_wandb_specs(args.wandb_run, family_keys)

    rows = parse_all(families, wandb_runs, args.prefer_wandb)
    if not rows:
        raise SystemExit("No metrics found. Check log globs or pass --wandb-run with --prefer-wandb.")

    out_path = args.out.expanduser()
    csv_path = args.csv.expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    make_plot(rows, families, out_path, args.title)
    write_csv(rows, csv_path)
    print_summary(rows, families, out_path, csv_path)


if __name__ == "__main__":
    main()
