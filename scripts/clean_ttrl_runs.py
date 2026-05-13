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
- Optional LoRA compaction mode copies each GRPO
  global_step_N/actor/lora_adapter/ to lora_archive/global_step_N/ and then
  removes the heavy global_step_N directory. This preserves inference/probing
  adapters but drops resumability for those checkpoints. It is intended only
  for old finished runs and requires an age threshold when used with --all.

Examples:
    python scripts/clean_ttrl_runs.py --experiment GRPO-bio-difforder-fix8-seed0-lr3e-5-temp0.7
    python scripts/clean_ttrl_runs.py --all
    python scripts/clean_ttrl_runs.py --all --keep-fallbacks 2 --apply
    python scripts/clean_ttrl_runs.py --all --delete-val-outputs --delete-lora-archive --apply
    python scripts/clean_ttrl_runs.py --all --compact-lora-archive --older-than-days 14
    python scripts/clean_ttrl_runs.py --all --compact-lora-archive --before-date 2026-04-20 --apply
"""

from __future__ import annotations

import argparse
import datetime as dt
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


@dataclass(frozen=True)
class LoraCompaction:
    step_dir: Path
    dest_dir: Path
    source_lora_dir: Path
    copy_needed: bool
    delete_bytes: int
    copy_bytes: int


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
        "--compact-lora-archive",
        action="store_true",
        help=(
            "For GRPO LoRA checkpoints, copy global_step_N/actor/lora_adapter/ "
            "to lora_archive/global_step_N/ and delete global_step_N. "
            "Drops checkpoint resumability; dry-run by default."
        ),
    )
    age = parser.add_mutually_exclusive_group()
    age.add_argument(
        "--older-than-days",
        type=float,
        default=None,
        help=(
            "Only consider paths whose mtime is at least this many days old. "
            "In --compact-lora-archive mode this applies to each global_step_* checkpoint; "
            "otherwise it applies to experiment directories."
        ),
    )
    age.add_argument(
        "--before-date",
        default=None,
        help=(
            "Only consider paths whose mtime is before this local date (YYYY-MM-DD). "
            "In --compact-lora-archive mode this applies to each global_step_* checkpoint; "
            "otherwise it applies to experiment directories."
        ),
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


def age_cutoff(args: argparse.Namespace) -> float | None:
    if args.older_than_days is not None:
        if args.older_than_days < 0:
            raise SystemExit("--older-than-days must be >= 0")
        cutoff = dt.datetime.now() - dt.timedelta(days=args.older_than_days)
        return cutoff.timestamp()

    if args.before_date is not None:
        try:
            cutoff_date = dt.date.fromisoformat(args.before_date)
        except ValueError as exc:
            raise SystemExit("--before-date must use YYYY-MM-DD") from exc
        return dt.datetime.combine(cutoff_date, dt.time.min).timestamp()

    return None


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

    cutoff = age_cutoff(args)

    if args.experiment:
        exp_dir = (ROOT / args.experiment).resolve()
        if exp_dir.parent != ROOT or not exp_dir.exists() or not exp_dir.is_dir():
            raise SystemExit(f"Experiment not found under {ROOT}: {args.experiment}")
        if cutoff is not None and not args.compact_lora_archive and exp_dir.stat().st_mtime >= cutoff:
            raise SystemExit(
                f"Experiment does not pass age threshold: {args.experiment} "
                f"(mtime {dt.datetime.fromtimestamp(exp_dir.stat().st_mtime).isoformat(timespec='seconds')})"
            )
        return [exp_dir]

    if args.compact_lora_archive and cutoff is None:
        raise SystemExit("--all --compact-lora-archive requires --older-than-days or --before-date")

    experiments = sorted(path for path in ROOT.iterdir() if path.is_dir())
    if cutoff is not None and not args.compact_lora_archive:
        experiments = [path for path in experiments if path.stat().st_mtime < cutoff]
    return experiments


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


def is_lora_adapter_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "adapter_config.json").is_file()
        and (
            (path / "adapter_model.safetensors").is_file()
            or (path / "adapter_model.bin").is_file()
        )
    )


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


def plan_lora_compaction(exp_dir: Path, cutoff: float | None) -> tuple[list[LoraCompaction], list[str]]:
    notes: list[str] = []
    checkpoints = list_checkpoints(exp_dir)
    if not checkpoints:
        notes.append("skip: no global_step_* directories")
        return [], notes

    plans: list[LoraCompaction] = []
    skipped_no_lora = 0
    skipped_bad_dest = 0
    skipped_non_grpo = 0
    skipped_new = 0

    for info in checkpoints:
        if cutoff is not None and info.path.stat().st_mtime >= cutoff:
            skipped_new += 1
            continue
        source_lora = info.path / "actor" / "lora_adapter"
        if not (info.path / "actor").is_dir():
            skipped_non_grpo += 1
            continue
        if not is_lora_adapter_dir(source_lora):
            skipped_no_lora += 1
            continue

        dest = exp_dir / "lora_archive" / info.path.name
        copy_needed = True
        if dest.exists():
            if is_lora_adapter_dir(dest):
                copy_needed = False
            else:
                skipped_bad_dest += 1
                notes.append(f"skip {info.path.name}: destination exists but is not a valid LoRA adapter: {dest}")
                continue

        delete_bytes = dir_size_bytes(info.path)
        copy_bytes = 0 if not copy_needed else dir_size_bytes(source_lora)
        plans.append(
            LoraCompaction(
                step_dir=info.path,
                dest_dir=dest,
                source_lora_dir=source_lora,
                copy_needed=copy_needed,
                delete_bytes=delete_bytes,
                copy_bytes=copy_bytes,
            )
        )

    if skipped_non_grpo:
        notes.append(f"skipped non-GRPO/global-step layouts: {skipped_non_grpo}")
    if skipped_no_lora:
        notes.append(f"skipped checkpoints without actor/lora_adapter: {skipped_no_lora}")
    if skipped_bad_dest:
        notes.append(f"skipped checkpoints with invalid existing lora_archive destination: {skipped_bad_dest}")
    if skipped_new:
        notes.append(f"skipped checkpoints newer than age threshold: {skipped_new}")
    notes.append(f"compact candidates: {len(plans)}")
    return plans, notes


def delete_dirs(paths: list[Path]) -> None:
    for path in paths:
        shutil.rmtree(path)


def apply_lora_compactions(plans: list[LoraCompaction]) -> None:
    for plan in plans:
        if plan.copy_needed:
            plan.dest_dir.parent.mkdir(parents=True, exist_ok=True)
            tmp_dest = plan.dest_dir.with_name(plan.dest_dir.name + ".tmp_compacting")
            if tmp_dest.exists():
                shutil.rmtree(tmp_dest)
            shutil.copytree(plan.source_lora_dir, tmp_dest)
            if not is_lora_adapter_dir(tmp_dest):
                shutil.rmtree(tmp_dest, ignore_errors=True)
                raise RuntimeError(f"Copied LoRA adapter failed validation: {tmp_dest}")
            tmp_dest.rename(plan.dest_dir)
        elif not is_lora_adapter_dir(plan.dest_dir):
            raise RuntimeError(f"Existing LoRA archive failed validation: {plan.dest_dir}")

        shutil.rmtree(plan.step_dir)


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
    if args.compact_lora_archive and (args.delete_lora_archive or args.delete_val_outputs):
        print(
            "--compact-lora-archive cannot be combined with --delete-lora-archive or --delete-val-outputs",
            file=sys.stderr,
        )
        return 2

    cutoff = age_cutoff(args)
    experiments = choose_experiments(args)

    print(f"Root: {ROOT}")
    print(f"Mode: {'APPLY' if args.apply else 'DRY-RUN'}")
    print(f"Keep older resumable fallbacks: {args.keep_fallbacks}")
    print(f"Delete val_outputs/: {args.delete_val_outputs}")
    print(f"Delete lora_archive/: {args.delete_lora_archive}")
    print(f"Compact global_step LoRA adapters into lora_archive/: {args.compact_lora_archive}")
    if args.older_than_days is not None:
        threshold_target = "checkpoint" if args.compact_lora_archive else "experiment"
        print(f"Age threshold: {threshold_target} mtime older than {args.older_than_days:g} day(s)")
    if args.before_date is not None:
        threshold_target = "checkpoint" if args.compact_lora_archive else "experiment"
        print(f"Age threshold: {threshold_target} mtime before {args.before_date}")
    print()

    if args.compact_lora_archive:
        total_candidates = 0
        total_skipped = 0
        total_delete_bytes = 0
        total_copy_bytes = 0
        per_exp_compactions: list[tuple[Path, list[LoraCompaction]]] = []

        for exp_dir in experiments:
            print(f"=== {exp_dir.name} ===")
            plans, notes = plan_lora_compaction(exp_dir, cutoff)
            for note in notes:
                print(f"  {note}")

            if notes and notes[0].startswith("skip:"):
                total_skipped += 1
                print()
                continue

            if plans:
                for plan in plans:
                    copy_msg = (
                        f"copy {plan.source_lora_dir} -> {plan.dest_dir} ({fmt_gb(plan.copy_bytes)})"
                        if plan.copy_needed
                        else f"keep existing {plan.dest_dir}"
                    )
                    action = "compact" if args.apply else "would compact"
                    print(
                        f"  {action}: {plan.step_dir.name}; {copy_msg}; "
                        f"delete global_step ({fmt_gb(plan.delete_bytes)})"
                    )
                    total_delete_bytes += plan.delete_bytes
                    total_copy_bytes += plan.copy_bytes
            else:
                print("  nothing to compact")

            total_candidates += len(plans)
            per_exp_compactions.append((exp_dir, plans))
            print()

        net = total_delete_bytes - total_copy_bytes
        verb = "would free" if not args.apply else "will free"
        print(
            f"Summary: {total_candidates} checkpoint(s) across {len(per_exp_compactions)} experiment(s); "
            f"skipped {total_skipped}. Estimated {verb}: {fmt_gb(max(0, net))} "
            f"(delete {fmt_gb(total_delete_bytes)}, copy {fmt_gb(total_copy_bytes)})."
        )

        if not args.apply:
            return 0

        if total_candidates == 0:
            print("Nothing to compact; exiting.")
            return 0

        if not args.yes:
            if not confirm_prompt():
                print("Aborted — no compaction performed.")
                return 1

        for _, plans in per_exp_compactions:
            apply_lora_compactions(plans)
        print(f"Compacted {total_candidates} checkpoint(s); freed approximately {fmt_gb(max(0, net))}.")
        return 0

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
