#!/usr/bin/env python3
"""Conservatively clean old checkpoints under ~/scratch/ttrl_runs.

This script is intentionally hard-coded to operate only on:
    ~/scratch/ttrl_runs

Safety model:
- Dry-run by default. Use --apply to actually delete.
- With --apply, always prompts for an interactive "yes, clean." confirmation
  before touching anything.
- Refuses to touch an experiment unless it has a valid
  latest_checkpointed_iteration.txt that points to a resumable checkpoint.
- Keeps the tracked latest resumable checkpoint.
- Keeps any newer checkpoint directories, to avoid touching in-progress saves.
- Keeps a configurable number of older resumable fallback checkpoints.
- Deletes only older global_step_* directories that are not part of the keep set.
- NEVER touches val_outputs/, lora_archive/, or any other non-global_step_*
  artifact unless explicitly opted in via --delete-val-outputs /
  --delete-lora-archive.

Examples:
    python scripts/clean_ttrl_runs.py --experiment GRPO-bio-difforder-fix8-seed0-lr3e-5-temp0.7
    python scripts/clean_ttrl_runs.py --all
    python scripts/clean_ttrl_runs.py --all --keep-fallbacks 2 --apply
    python scripts/clean_ttrl_runs.py --all --delete-val-outputs --delete-lora-archive --apply
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path("~/scratch/ttrl_runs").expanduser().resolve()
STEP_RE = re.compile(r"^global_step_(\d+)$")


@dataclass(frozen=True)
class CheckpointInfo:
    path: Path
    step: int
    resumable: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--experiment",
        help="Exact experiment directory name under ~/scratch/ttrl_runs.",
    )
    target.add_argument(
        "--all",
        action="store_true",
        help="Consider all experiment directories under ~/scratch/ttrl_runs.",
    )
    parser.add_argument(
        "--keep-fallbacks",
        type=int,
        default=2,
        help="Number of older resumable checkpoints to keep in addition to the latest tracked one. Default: 2.",
    )
    parser.add_argument(
        "--delete-val-outputs",
        action="store_true",
        help="Also delete each experiment's val_outputs/ directory. Off by default.",
    )
    parser.add_argument(
        "--delete-lora-archive",
        action="store_true",
        help="Also delete each experiment's lora_archive/ directory. Off by default.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually delete directories (after interactive confirmation). Default is dry-run.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip the interactive confirmation prompt. Only meaningful with --apply.",
    )
    return parser.parse_args()


def is_resumable_checkpoint(step_dir: Path) -> bool:
    actor_dir = step_dir / "actor"
    required_actor_files = [
        actor_dir / "model_world_size_1_rank_0.pt",
        actor_dir / "optim_world_size_1_rank_0.pt",
        actor_dir / "extra_state_world_size_1_rank_0.pt",
        actor_dir / "fsdp_config.json",
    ]
    required_files = [step_dir / "data.pt", *required_actor_files]
    return all(path.exists() for path in required_files)


def list_checkpoints(exp_dir: Path) -> list[CheckpointInfo]:
    infos: list[CheckpointInfo] = []
    for child in exp_dir.iterdir():
        if not child.is_dir():
            continue
        match = STEP_RE.match(child.name)
        if not match:
            continue
        step = int(match.group(1))
        infos.append(CheckpointInfo(path=child, step=step, resumable=is_resumable_checkpoint(child)))
    return sorted(infos, key=lambda info: info.step)


def read_latest_tracked_step(exp_dir: Path) -> int | None:
    tracker = exp_dir / "latest_checkpointed_iteration.txt"
    if not tracker.exists():
        return None
    try:
        return int(tracker.read_text().strip())
    except ValueError:
        return None


def choose_experiments(args: argparse.Namespace) -> list[Path]:
    if not ROOT.exists():
        raise SystemExit(f"Root does not exist: {ROOT}")

    if args.experiment:
        exp_dir = (ROOT / args.experiment).resolve()
        if exp_dir.parent != ROOT or not exp_dir.exists() or not exp_dir.is_dir():
            raise SystemExit(f"Experiment not found under {ROOT}: {args.experiment}")
        return [exp_dir]

    return sorted(path for path in ROOT.iterdir() if path.is_dir())


def dir_size_bytes(path: Path) -> int:
    total = 0
    for dirpath, _, filenames in os.walk(path, followlinks=False):
        for name in filenames:
            fp = Path(dirpath) / name
            try:
                total += fp.lstat().st_size
            except OSError:
                pass
    return total


def fmt_gb(n_bytes: int) -> str:
    return f"{n_bytes / (1024 ** 3):.2f} GB"


def plan_cleanup(
    exp_dir: Path,
    keep_fallbacks: int,
    delete_val_outputs: bool,
    delete_lora_archive: bool,
) -> tuple[list[Path], list[str]]:
    notes: list[str] = []
    checkpoints = list_checkpoints(exp_dir)
    tracked_step = read_latest_tracked_step(exp_dir)

    if tracked_step is None:
        notes.append("skip: missing or invalid latest_checkpointed_iteration.txt")
        return [], notes

    by_step = {info.step: info for info in checkpoints}
    tracked = by_step.get(tracked_step)
    if tracked is None:
        notes.append(f"skip: tracker points to missing checkpoint global_step_{tracked_step}")
        return [], notes

    if not tracked.resumable:
        notes.append(f"skip: tracked checkpoint global_step_{tracked_step} is not fully resumable")
        return [], notes

    resumable_steps = [info.step for info in checkpoints if info.resumable]
    older_resumable = [step for step in resumable_steps if step < tracked_step]
    newer_or_equal = {info.step for info in checkpoints if info.step >= tracked_step}

    keep_steps = {tracked_step}
    keep_steps.update(newer_or_equal)
    keep_steps.update(older_resumable[-max(0, keep_fallbacks) :])

    deletable: list[Path] = []
    for info in checkpoints:
        if info.step in keep_steps:
            continue
        if info.step > tracked_step:
            continue
        deletable.append(info.path)

    notes.append(f"tracked latest resumable checkpoint: global_step_{tracked_step}")
    notes.append(
        "kept fallback resumable checkpoints: "
        + (
            ", ".join(f"global_step_{step}" for step in older_resumable[-max(0, keep_fallbacks) :])
            if older_resumable[-max(0, keep_fallbacks) :]
            else "<none>"
        )
    )

    if delete_val_outputs:
        val_dir = exp_dir / "val_outputs"
        if val_dir.is_dir():
            deletable.append(val_dir)
            notes.append("opt-in: val_outputs/ queued for deletion")
    if delete_lora_archive:
        lora_dir = exp_dir / "lora_archive"
        if lora_dir.is_dir():
            deletable.append(lora_dir)
            notes.append("opt-in: lora_archive/ queued for deletion")

    notes.append(f"delete candidates: {len(deletable)}")
    return deletable, notes


def delete_dirs(paths: list[Path]) -> None:
    for path in paths:
        shutil.rmtree(path)


def confirm_prompt() -> bool:
    sentinel = "yes, clean."
    try:
        sys.stdout.write(f"Type '{sentinel}' to proceed with deletion: ")
        sys.stdout.flush()
        reply = input()
    except EOFError:
        return False
    return reply.strip() == sentinel


def main() -> int:
    args = parse_args()
    if args.keep_fallbacks < 0:
        print("--keep-fallbacks must be >= 0", file=sys.stderr)
        return 2

    experiments = choose_experiments(args)

    print(f"Root: {ROOT}")
    print(f"Mode: {'APPLY' if args.apply else 'DRY-RUN'}")
    print(f"Keep older resumable fallbacks: {args.keep_fallbacks}")
    print(f"Delete val_outputs/: {args.delete_val_outputs}")
    print(f"Delete lora_archive/: {args.delete_lora_archive}")
    print()

    total_delete = 0
    total_skipped = 0
    total_bytes = 0
    per_exp_plans: list[tuple[Path, list[Path]]] = []

    for exp_dir in experiments:
        print(f"=== {exp_dir.name} ===")
        deletable, notes = plan_cleanup(
            exp_dir,
            args.keep_fallbacks,
            args.delete_val_outputs,
            args.delete_lora_archive,
        )
        for note in notes:
            print(f"  {note}")

        if notes and notes[0].startswith("skip:"):
            total_skipped += 1
            print()
            continue

        exp_bytes = 0
        if deletable:
            for path in deletable:
                size = dir_size_bytes(path)
                exp_bytes += size
                action = "delete" if args.apply else "would delete"
                print(f"  {action}: {path}  ({fmt_gb(size)})")
        else:
            print("  nothing to delete")

        if deletable:
            print(f"  subtotal: {fmt_gb(exp_bytes)}")
        total_delete += len(deletable)
        total_bytes += exp_bytes
        per_exp_plans.append((exp_dir, deletable))
        print()

    verb = "would free" if not args.apply else "will free"
    print(
        f"Summary: {total_delete} path(s) across {len(per_exp_plans)} experiment(s); "
        f"skipped {total_skipped}. Estimated {verb}: {fmt_gb(total_bytes)}."
    )

    if not args.apply:
        return 0

    if total_delete == 0:
        print("Nothing to delete; exiting.")
        return 0

    if not args.yes:
        if not confirm_prompt():
            print("Aborted — no deletions performed.")
            return 1

    for _, paths in per_exp_plans:
        delete_dirs(paths)
    print(f"Deleted {total_delete} path(s); freed approximately {fmt_gb(total_bytes)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
