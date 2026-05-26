#!/usr/bin/env python3
"""Plot physics Polya-prompt GRPO against vanilla GRPO.

Parses local Slurm logs for:
- vanilla: physics-baseline-fix1 jobs 9244861-9244863
- Polya: sciknoweval-physics-polya jobs 9601327-9601329

Outputs:
- plots/polya_vs_vanilla_physics.png
- plots/polya_vs_vanilla_physics.csv
- plots/polya_vs_vanilla_physics_summary.json
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


SCRATCH = Path("/home/mila/a/aghajohm/scratch")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
FLOAT_PATTERN = r"[-+]?(?:nan|inf|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"


@dataclass(frozen=True)
class Family:
    key: str
    label: str
    color: str
    log_glob: str


FAMILIES = (
    Family(
        key="vanilla",
        label="vanilla GRPO",
        color="#111111",
        log_glob=str(SCRATCH / "slurm_logs/physics-baseline-fix1-seed[0-2]-924486*.out"),
    ),
    Family(
        key="polya",
        label="Polya prompt GRPO",
        color="#1f77b4",
        log_glob=str(SCRATCH / "slurm_logs/sciknoweval-physics-polya-seed[0-2]-960132*.out"),
    ),
)

METRICS = {
    "train_reward": ("critic/rewards/mean", "critic/score/mean"),
    "test_sampled_acc": (
        "val-sampled-core/sciknoweval/acc/mean@4",
        "val-sampled-aux/sciknoweval/reward/mean@4",
        "val-sampled-aux/sciknoweval/score/mean@4",
        "val-sampled-aux/sciknoweval/acc/mean@4",
    ),
    "test_greedy_acc": (
        "val-greedy-core/sciknoweval/acc/mean@1",
        "val-greedy-aux/sciknoweval/reward/mean@1",
        "val-greedy-aux/sciknoweval/score/mean@1",
        "val-greedy-aux/sciknoweval/acc/mean@1",
    ),
    "entropy": ("actor/entropy",),
    "response_max_len": ("response_length/max", "response_length_non_aborted/max"),
}


def clean_line(line: str) -> str:
    return ANSI_RE.sub("", line)


def extract_float(line: str, key: str) -> float | None:
    match = re.search(
        re.escape(key) + r"\s*[:=]\s*(?:np\.[A-Za-z0-9_]+\()?\s*(" + FLOAT_PATTERN + r")",
        line,
    )
    if not match:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def first_float(line: str, keys: Iterable[str]) -> float | None:
    for key in keys:
        value = extract_float(line, key)
        if value is not None:
            return value
    return None


def extract_step(line: str) -> int | None:
    value = extract_float(line, "training/global_step")
    if value is not None:
        return int(value)
    match = re.search(r"\bstep:(\d+)\s+-", line)
    return int(match.group(1)) if match else None


def parse_seed(path: Path) -> int:
    match = re.search(r"seed[-_]?(\d+)", str(path))
    if not match:
        raise ValueError(f"Could not parse seed from {path}")
    return int(match.group(1))


def parse_logs() -> list[dict[str, Any]]:
    rows_by_key: dict[tuple[str, int, int], dict[str, Any]] = {}
    for family in FAMILIES:
        for raw_path in sorted(glob.glob(family.log_glob)):
            path = Path(raw_path)
            seed = parse_seed(path)
            mtime = path.stat().st_mtime
            with path.open(errors="ignore") as handle:
                for raw_line in handle:
                    if "step:" not in raw_line and "training/global_step" not in raw_line:
                        continue
                    line = clean_line(raw_line)
                    step = extract_step(line)
                    if step is None:
                        continue
                    parsed: dict[str, Any] = {
                        "family": family.key,
                        "label": family.label,
                        "seed": seed,
                        "step": step,
                        "path": str(path),
                        "source_mtime": mtime,
                    }
                    found = False
                    for metric, keys in METRICS.items():
                        value = first_float(line, keys)
                        if value is not None:
                            parsed[metric] = value
                            found = True
                    if not found:
                        continue
                    key = (family.key, seed, step)
                    row = rows_by_key.setdefault(key, parsed)
                    newer = mtime >= float(row.get("source_mtime", 0))
                    for field, value in parsed.items():
                        if field not in row or (newer and field not in {"family", "label", "seed", "step"}):
                            row[field] = value
    return sorted(rows_by_key.values(), key=lambda row: (row["family"], row["seed"], row["step"]))


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fields = ["family", "label", "seed", "step", *METRICS.keys(), "path"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for family in FAMILIES:
        fam_rows = [row for row in rows if row["family"] == family.key]
        fam_summary: dict[str, Any] = {"n_rows": len(fam_rows), "label": family.label}
        for metric in METRICS:
            vals = [(int(row["step"]), float(row[metric])) for row in fam_rows if metric in row]
            if not vals:
                continue
            best = max(vals, key=lambda item: item[1])
            latest_by_seed = {}
            for step, value in vals:
                latest_by_seed[step] = value
            latest_step = max(latest_by_seed)
            fam_summary[metric] = {
                "best": best[1],
                "best_step": best[0],
                "latest": latest_by_seed[latest_step],
                "latest_step": latest_step,
            }
        summary[family.key] = fam_summary
    return summary


def plot(rows: list[dict[str, Any]], out_path: Path) -> None:
    import matplotlib.pyplot as plt

    panels = [
        ("train_reward", "Train reward", (0, 1.02)),
        ("test_sampled_acc", "Test acc, sampled mean@4", (0, 1.02)),
        ("entropy", "Actor entropy", None),
        ("response_max_len", "Train response max length", (0, 8500)),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=False)
    axes = axes.ravel()
    for ax, (metric, title, ylim) in zip(axes, panels, strict=True):
        for family in FAMILIES:
            fam_rows = [row for row in rows if row["family"] == family.key and metric in row]
            by_seed: dict[int, list[tuple[int, float]]] = defaultdict(list)
            by_step: dict[int, list[float]] = defaultdict(list)
            for row in fam_rows:
                step = int(row["step"])
                value = float(row[metric])
                by_seed[int(row["seed"])].append((step, value))
                by_step[step].append(value)
            for seed, points in sorted(by_seed.items()):
                points = sorted(points)
                ax.plot(
                    [point[0] for point in points],
                    [point[1] for point in points],
                    color=family.color,
                    alpha=0.22,
                    linewidth=1.0,
                    label=f"{family.label} seed{seed}",
                )
            mean_points = sorted((step, sum(vals) / len(vals)) for step, vals in by_step.items())
            if mean_points:
                ax.plot(
                    [point[0] for point in mean_points],
                    [point[1] for point in mean_points],
                    color=family.color,
                    linewidth=2.4,
                    label=f"{family.label} mean",
                )
        ax.set_title(title)
        ax.set_xlabel("Training step")
        ax.grid(True, alpha=0.25)
        if ylim is not None:
            ax.set_ylim(*ylim)

    handles, labels = axes[0].get_legend_handles_labels()
    mean_handles = [handle for handle, label in zip(handles, labels, strict=True) if label.endswith("mean")]
    mean_labels = [label for label in labels if label.endswith("mean")]
    fig.legend(mean_handles, mean_labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Physics GRPO: Polya Prompt vs Vanilla", y=0.98)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(out_path, dpi=180)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("plots"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = parse_logs()
    csv_path = args.out_dir / "polya_vs_vanilla_physics.csv"
    png_path = args.out_dir / "polya_vs_vanilla_physics.png"
    summary_path = args.out_dir / "polya_vs_vanilla_physics_summary.json"
    write_csv(rows, csv_path)
    plot(rows, png_path)
    summary = summarize(rows)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {png_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
