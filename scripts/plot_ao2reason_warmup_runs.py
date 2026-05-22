#!/usr/bin/env python3
"""Plot chemistry and physics answer-only-to-reasoning warm-start RL runs.

The defaults target the current warm-start sweeps:

- chemistry: sciknoweval-chemistry-ao2reason_s1step1320-seed[0-2]-95238*.out
- physics: sciknoweval-physics-ao2reason_aolr1e5s0step820-seed[0-2]-953079*.out

The figure has one column per domain and plots train reward, sampled/greedy
validation reward, and actor entropy over RL step.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.plot_answeronly_vs_vanilla_rewards import (
    RunFamily,
    make_plot,
    metric_summary,
    parse_all,
    parse_wandb_specs,
    write_csv,
)


DEFAULT_CHEMISTRY_GLOB = (
    "~/scratch/slurm_logs/sciknoweval-chemistry-ao2reason_s1step1320-seed[0-2]-95238*.out"
)
DEFAULT_PHYSICS_GLOB = (
    "~/scratch/slurm_logs/sciknoweval-physics-ao2reason_aolr1e5s0step820-seed[0-2]-953079*.out"
)
DEFAULT_OUT = Path("ao2reason_warmup_chemistry_physics_train_test_entropy.png")
DEFAULT_CSV = Path("ao2reason_warmup_chemistry_physics_train_test_entropy.csv")


def make_families(args: argparse.Namespace) -> tuple[RunFamily, ...]:
    families = (
        RunFamily(
            key="chemistry_ao2reason",
            domain="chemistry",
            variant="AO -> reasoning",
            label="Chemistry AO -> reasoning",
            color="#1f77b4",
            log_glob=args.chemistry_log_glob,
        ),
        RunFamily(
            key="physics_ao2reason",
            domain="physics",
            variant="AO -> reasoning",
            label="Physics AO -> reasoning",
            color="#ff7f0e",
            log_glob=args.physics_log_glob,
        ),
    )
    if args.domains:
        requested = {domain.strip().lower() for domain in args.domains.split(",") if domain.strip()}
        valid = {family.domain for family in families}
        unknown = sorted(requested - valid)
        if unknown:
            raise SystemExit(f"Unknown domain(s) in --domains: {', '.join(unknown)}")
        families = tuple(family for family in families if family.domain in requested)
    return families


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output PNG path.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Output CSV path.")
    parser.add_argument(
        "--title",
        default="Answer-only-to-reasoning warm-start RL",
        help="Figure title.",
    )
    parser.add_argument(
        "--domains",
        help="Comma-separated domain subset to plot: chemistry, physics, or chemistry,physics.",
    )
    parser.add_argument(
        "--chemistry-log-glob",
        default=DEFAULT_CHEMISTRY_GLOB,
        help="Slurm .out glob for the chemistry warm-start family.",
    )
    parser.add_argument(
        "--physics-log-glob",
        default=DEFAULT_PHYSICS_GLOB,
        help="Slurm .out glob for the physics warm-start family.",
    )
    parser.add_argument(
        "--wandb-run",
        action="append",
        default=[],
        metavar="FAMILY=ENTITY/PROJECT/RUN_ID",
        help="Optional W&B fallback. FAMILY is chemistry_ao2reason or physics_ao2reason.",
    )
    parser.add_argument(
        "--prefer-wandb",
        action="store_true",
        help="Use supplied W&B runs instead of local logs for those families.",
    )
    parser.add_argument("--csv-only", action="store_true", help="Only write the parsed metric CSV.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    families = make_families(args)
    family_keys = {family.key for family in families}
    wandb_runs = parse_wandb_specs(args.wandb_run, family_keys)

    rows = parse_all(families, wandb_runs, args.prefer_wandb)
    if not rows:
        raise SystemExit("No metrics found. Check log globs or pass --wandb-run with --prefer-wandb.")

    csv_path = args.csv.expanduser()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(rows, csv_path)

    out_path = args.out.expanduser()
    if not args.csv_only:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        make_plot(rows, families, out_path, args.title)

    if not args.csv_only:
        print(f"Wrote {out_path}")
    print(f"Wrote {csv_path}")
    for family in families:
        print(f"{family.label}:")
        for metric in ("train_reward", "test_reward", "test_reward_greedy", "entropy"):
            print(f"  {metric}: {metric_summary(rows, family, metric)}")


if __name__ == "__main__":
    main()
