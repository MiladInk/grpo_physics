#!/usr/bin/env python3
"""Plot physics incorrect-trajectory runs against vanilla GRPO.

The defaults target the May 2026 physics incorrect-trajectory coefficient
sweep and the matched vanilla physics GRPO baseline:

- vanilla: `physics-baseline-fix1`, jobs 9244861-9244863
- incorrect-trajectory: coefficients 1.0, 0.3, 0.1, 0.03

Outputs:
- `plots/incorrecttraj_physics_vs_vanilla_metrics.png`
- `plots/incorrecttraj_physics_vs_vanilla_metrics.csv`
- `plots/incorrecttraj_physics_vs_vanilla_metrics_summary.json`
- `plots/incorrecttraj_physics_vs_vanilla_choices.png`
- `plots/incorrecttraj_physics_vs_vanilla_choices.csv`
- `plots/incorrecttraj_physics_vs_vanilla_choice_summary.json`

The older vanilla physics logs do not contain `choice_dist/*` metrics and the
local vanilla validation dumps are absent, so the choice plot uses the available
post-hoc seed0 step300 original train/test eval for vanilla choices. For the
incorrect-trajectory runs, the validation choice plot uses logged sampled
validation metrics (`val-sampled-*/choice_dist/*`), not saved greedy
`val_outputs/*.jsonl` dumps.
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
DEFAULT_OUT_DIR = Path("plots")
LETTERS = ("A", "B", "C", "D", "invalid")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
FLOAT_PATTERN = r"[-+]?(?:nan|inf|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"


@dataclass(frozen=True)
class Family:
    key: str
    label: str
    color: str
    log_glob: str
    run_dir: Path | None = None
    seed: int | None = None


DEFAULT_FAMILIES = (
    Family(
        key="vanilla",
        label="vanilla GRPO",
        color="#111111",
        log_glob=str(SCRATCH / "slurm_logs/physics-baseline-fix1-seed[0-2]-*.out"),
    ),
    Family(
        key="coef1",
        label="incorrecttraj coef=1.0",
        color="#d62728",
        log_glob=str(SCRATCH / "slurm_logs/sciknoweval-physics-incorrecttraj_r2-seed0-9631295.out"),
        run_dir=SCRATCH / "ttrl_runs/GRPO-physics-incorrecttraj_r2-seed0-lr3e-5-temp0.7",
        seed=0,
    ),
    Family(
        key="coef03",
        label="incorrecttraj coef=0.3",
        color="#ff7f0e",
        log_glob=str(SCRATCH / "slurm_logs/sciknoweval-physics-incorrecttraj_c0p3-seed0-9633094.out"),
        run_dir=SCRATCH / "ttrl_runs/GRPO-physics-incorrecttraj_c0p3-seed0-lr3e-5-temp0.7",
        seed=0,
    ),
    Family(
        key="coef01",
        label="incorrecttraj coef=0.1",
        color="#1f77b4",
        log_glob=str(SCRATCH / "slurm_logs/sciknoweval-physics-incorrecttraj_c0p1-seed0-9633790.out"),
        run_dir=SCRATCH / "ttrl_runs/GRPO-physics-incorrecttraj_c0p1-seed0-lr3e-5-temp0.7",
        seed=0,
    ),
    Family(
        key="coef003",
        label="incorrecttraj coef=0.03",
        color="#2ca02c",
        log_glob=str(SCRATCH / "slurm_logs/sciknoweval-physics-incorrecttraj_c0p03-seed0-9633789.out"),
        run_dir=SCRATCH / "ttrl_runs/GRPO-physics-incorrecttraj_c0p03-seed0-lr3e-5-temp0.7",
        seed=0,
    ),
)

METRIC_KEYS = {
    "train_reward": ("critic/rewards/mean", "critic/score/mean"),
    "val_sampled_reward": (
        "val-sampled-core/sciknoweval/acc/mean@4",
        "val-sampled-aux/sciknoweval/reward/mean@4",
        "val-sampled-aux/sciknoweval/score/mean@4",
        "val-sampled-aux/sciknoweval/acc/mean@4",
    ),
    "val_greedy_reward": (
        "val-greedy-core/sciknoweval/acc/mean@1",
        "val-greedy-aux/sciknoweval/reward/mean@1",
        "val-greedy-aux/sciknoweval/score/mean@1",
        "val-greedy-aux/sciknoweval/acc/mean@1",
    ),
    "entropy": ("actor/entropy",),
    "aux_entropy": ("incorrect_trajectory_modeling/aux_entropy",),
    "response_clip": ("response_length/clip_ratio",),
}

CHOICE_KEYS: dict[str, tuple[str, ...]] = {}
for split, prefixes in (
    ("train", ("train/choice_dist",)),
    ("val_sampled", ("val-sampled-aux/choice_dist", "val-sampled-core/choice_dist")),
    ("val_greedy", ("val-greedy-aux/choice_dist", "val-greedy-core/choice_dist")),
):
    for letter in LETTERS:
        CHOICE_KEYS[f"{split}_{letter}"] = tuple(f"{prefix}/{letter}" for prefix in prefixes)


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


def parse_seed(path: Path, default: int = 0) -> int:
    match = re.search(r"seed[-_]?(\d+)", str(path))
    return int(match.group(1)) if match else default


def parse_logs(families: tuple[Family, ...]) -> list[dict[str, Any]]:
    raw_rows: list[dict[str, Any]] = []
    for family in families:
        paths = [Path(path) for path in sorted(glob.glob(family.log_glob))]
        for path in paths:
            if not path.exists():
                continue
            seed = family.seed if family.seed is not None else parse_seed(path)
            mtime = path.stat().st_mtime
            with path.open(errors="ignore") as handle:
                for raw_line in handle:
                    if "step:" not in raw_line and "training/global_step" not in raw_line:
                        continue
                    line = clean_line(raw_line)
                    step = extract_step(line)
                    if step is None:
                        continue
                    row: dict[str, Any] = {
                        "family": family.key,
                        "label": family.label,
                        "seed": seed,
                        "step": step,
                        "path": str(path),
                        "source_mtime": mtime,
                    }
                    found = False
                    for metric, keys in METRIC_KEYS.items():
                        value = first_float(line, keys)
                        if value is not None:
                            row[metric] = value
                            found = True
                    for metric, keys in CHOICE_KEYS.items():
                        value = first_float(line, keys)
                        if value is not None:
                            row[metric] = value
                            found = True
                    if found:
                        raw_rows.append(row)

    merged: dict[tuple[str, int, int], dict[str, Any]] = {}
    for row in raw_rows:
        key = (str(row["family"]), int(row["seed"]), int(row["step"]))
        old = merged.get(key)
        if old is None:
            merged[key] = dict(row)
            continue
        newer = float(row.get("source_mtime", 0.0)) >= float(old.get("source_mtime", 0.0))
        for field, value in row.items():
            if field not in old or (newer and field not in {"family", "label", "seed", "step"}):
                old[field] = value
    return sorted(merged.values(), key=lambda row: (row["family"], row["seed"], row["step"]))


def normalize_pred(value: Any) -> str:
    text = str(value or "").strip().upper()
    return text if text in {"A", "B", "C", "D"} else "invalid"


def parse_saved_val_outputs(families: tuple[Family, ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for family in families:
        if family.run_dir is None:
            continue
        val_dir = family.run_dir / "val_outputs"
        if not val_dir.exists():
            continue
        for path in sorted(val_dir.glob("*.jsonl"), key=lambda p: int(p.stem) if p.stem.isdigit() else -1):
            if not path.stem.isdigit():
                continue
            counts = {letter: 0 for letter in LETTERS}
            acc_values: list[float] = []
            total = 0
            with path.open(errors="ignore") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    pred = normalize_pred(
                        record.get("pred")
                        or record.get("prediction")
                        or record.get("answer_pred")
                        or record.get("decoded_answer")
                    )
                    counts[pred] += 1
                    total += 1
                    score = record.get("acc", record.get("score", record.get("reward")))
                    if isinstance(score, (int, float)):
                        acc_values.append(float(score))
            if total == 0:
                continue
            row: dict[str, Any] = {
                "family": family.key,
                "label": family.label,
                "seed": family.seed or 0,
                "step": int(path.stem),
                "split": "val_saved",
                "acc": sum(acc_values) / len(acc_values) if acc_values else "",
                "path": str(path),
            }
            for letter in LETTERS:
                row[letter] = counts[letter] / total
            rows.append(row)
    return rows


def add_vanilla_posthoc_choices(metric_rows: list[dict[str, Any]], posthoc_path: Path) -> None:
    if not posthoc_path.exists():
        return
    with posthoc_path.open() as handle:
        records = json.load(handle)
    if not records:
        return
    record = records[0]
    step = int(record.get("step", 300))
    for panel in record.get("panels", []):
        title = panel.get("title", "")
        split = None
        if "Train" in title and "original" in title:
            split = "train"
        elif "Test" in title and "original" in title:
            split = "val_sampled"
        if split is None:
            continue

        counts = panel.get("choice_dist", {}) or {}
        total = sum(counts.get(letter, 0) for letter in ("A", "B", "C", "D"))
        choice_values = {
            letter: 0.0 if letter == "invalid" else counts.get(letter, 0) / total if total else 0.0
            for letter in LETTERS
        }
        row = next(
            (
                item
                for item in metric_rows
                if item["family"] == "vanilla" and int(item["seed"]) == 0 and int(item["step"]) == step
            ),
            None,
        )
        if row is None:
            row = {"family": "vanilla", "label": "vanilla GRPO", "seed": 0, "step": step, "path": str(posthoc_path)}
            metric_rows.append(row)
        for letter, value in choice_values.items():
            row[f"{split}_{letter}"] = value
        if split == "val_sampled":
            row["val_sampled_reward"] = panel.get("sample_acc", row.get("val_sampled_reward", ""))


def write_metrics_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fields = ["family", "label", "seed", "step", *METRIC_KEYS.keys()]
    for split in ("train", "val_sampled", "val_greedy"):
        fields.extend(f"{split}_{letter}" for letter in LETTERS)
    fields.append("path")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def write_choices_csv(train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]], path: Path) -> None:
    fields = ["family", "label", "seed", "step", "split", "acc", *LETTERS, "path"]
    rows: list[dict[str, Any]] = []
    for row in train_rows:
        out = {
            "family": row["family"],
            "label": row["label"],
            "seed": row["seed"],
            "step": row["step"],
            "split": "train",
            "path": row.get("path", ""),
        }
        for letter in LETTERS:
            out[letter] = row.get(letter, "")
        rows.append(out)
    rows.extend(val_rows)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in sorted(rows, key=lambda item: (item["family"], item["split"], int(item["step"]))):
            writer.writerow({field: row.get(field, "") for field in fields})


def series(rows: list[dict[str, Any]], family_key: str, metric: str) -> tuple[list[int], list[float], list[float]]:
    values_by_step: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        if row["family"] != family_key or metric not in row:
            continue
        values_by_step[int(row["step"])].append(float(row[metric]))
    steps = sorted(values_by_step)
    means: list[float] = []
    stds: list[float] = []
    for step in steps:
        values = values_by_step[step]
        mean = sum(values) / len(values)
        means.append(mean)
        stds.append(math.sqrt(sum((value - mean) ** 2 for value in values) / len(values)) if len(values) > 1 else 0.0)
    return steps, means, stds


def import_pyplot():
    try:
        import matplotlib
    except ModuleNotFoundError as exc:
        raise SystemExit("matplotlib is required; use /home/mila/a/aghajohm/scratch/envs/gs_vllm017/bin/python") from exc
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_metrics(rows: list[dict[str, Any]], families: tuple[Family, ...], path: Path) -> None:
    plt = import_pyplot()
    family_by_key = {family.key: family for family in families}
    order = [family.key for family in families]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    fig.suptitle("Physics incorrect-trajectory coefficient sweep vs vanilla GRPO", fontsize=15)

    panels = (
        ("train_reward", "Train reward", "reward", (0, 1.02)),
        ("val_sampled_reward", "Validation reward, sampled mean@4", "reward", (0, 1.02)),
        ("entropy", "Actor entropy", "nats/token", None),
        ("response_clip", "Train response clip / max-length fraction", "fraction", (0, 1.02)),
    )
    for ax, (metric, title, ylabel, ylim) in zip(axes.flat, panels):
        for family_key in order:
            family = family_by_key[family_key]
            steps, means, stds = series(rows, family_key, metric)
            if not steps:
                continue
            line_width = 2.5 if family_key == "vanilla" else 2.0
            ax.plot(steps, means, label=family.label, color=family.color, lw=line_width)
            if family_key == "vanilla" and any(stds):
                lower = [mean - std for mean, std in zip(means, stds)]
                upper = [mean + std for mean, std in zip(means, stds)]
                ax.fill_between(steps, lower, upper, color=family.color, alpha=0.10, lw=0)
        if metric == "val_sampled_reward":
            for family_key in order:
                if family_key == "vanilla":
                    continue
                family = family_by_key[family_key]
                steps, means, _stds = series(rows, family_key, "val_greedy_reward")
                if steps:
                    ax.plot(steps, means, color=family.color, lw=1.0, alpha=0.35, ls="--")
        ax.set_title(title)
        ax.set_xlabel("RL step")
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, color="#dddddd", lw=0.7)
        ax.legend(frameon=False, fontsize=8, loc="best")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def choice_rows(metric_rows: list[dict[str, Any]], prefix: str, split: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in metric_rows:
        if not any(f"{prefix}_{letter}" in row for letter in LETTERS):
            continue
        choice_row = {
            "family": row["family"],
            "label": row["label"],
            "seed": row["seed"],
            "step": row["step"],
            "split": split,
            "path": row.get("path", ""),
        }
        reward_key = "val_sampled_reward" if prefix == "val_sampled" else "train_reward"
        if reward_key in row:
            choice_row["acc"] = row[reward_key]
        for letter in LETTERS:
            choice_row[letter] = float(row.get(f"{prefix}_{letter}", 0.0))
        out.append(choice_row)
    return out


def plot_choices(train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]], families: tuple[Family, ...], path: Path) -> None:
    plt = import_pyplot()
    choice_colors = {"A": "#4c78a8", "B": "#f58518", "C": "#54a24b", "D": "#e45756", "invalid": "#9e9e9e"}
    family_by_key = {family.key: family for family in families}
    order = [family.key for family in families]
    fig, axes = plt.subplots(len(order), 2, figsize=(14, 13), sharex=False, constrained_layout=True)
    fig.suptitle("Choice distributions: train batches vs sampled validation", fontsize=15)

    def plot_panel(ax: Any, rows: list[dict[str, Any]], family_key: str) -> None:
        selected = [row for row in rows if row["family"] == family_key]
        if not selected:
            ax.text(0.5, 0.5, "no choice data", ha="center", va="center", transform=ax.transAxes, color="#777777")
            ax.set_ylim(0, 1)
            return
        by_step = {
            int(row["step"]): [float(row.get(letter, 0.0)) for letter in LETTERS]
            for row in selected
        }
        steps = sorted(by_step)
        matrix = [[by_step[step][i] for step in steps] for i in range(len(LETTERS))]
        if len(steps) == 1:
            x = steps[0]
            bottom = 0.0
            for i, letter in enumerate(LETTERS):
                value = matrix[i][0]
                ax.bar([x], [value], bottom=[bottom], width=12, color=choice_colors[letter])
                bottom += value
            ax.set_xlim(max(0, x - 35), x + 35)
        else:
            ax.stackplot(steps, matrix, colors=[choice_colors[letter] for letter in LETTERS], alpha=0.92)
            ax.set_xlim(min(steps), max(steps))
        ax.set_ylim(0, 1)
        ax.grid(True, color="#eeeeee", lw=0.6)

    for row_idx, family_key in enumerate(order):
        family = family_by_key[family_key]
        plot_panel(axes[row_idx][0], train_rows, family_key)
        plot_panel(axes[row_idx][1], val_rows, family_key)
        axes[row_idx][0].set_ylabel(f"{family.label}\nfraction")
        if row_idx == 0:
            axes[row_idx][0].set_title("Train choice distribution")
            axes[row_idx][1].set_title("Sampled validation choice distribution")
        if row_idx == len(order) - 1:
            axes[row_idx][0].set_xlabel("RL step")
            axes[row_idx][1].set_xlabel("RL step")
    handles = [plt.Line2D([0], [0], color=choice_colors[letter], lw=8) for letter in LETTERS]
    fig.legend(handles, LETTERS, loc="lower center", ncol=len(LETTERS), frameon=False, bbox_to_anchor=(0.5, -0.004))
    fig.text(
        0.5,
        0.015,
        "Validation column uses logged sampled validation choice_dist metrics; vanilla uses available post-hoc seed0 step300 sampled original test eval.",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def metric_summary(rows: list[dict[str, Any]], families: tuple[Family, ...]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for family in families:
        fam_rows = [row for row in rows if row["family"] == family.key]
        fam_summary: dict[str, Any] = {"label": family.label, "n_rows": len(fam_rows)}
        for metric in ("train_reward", "val_sampled_reward", "val_greedy_reward", "entropy", "response_clip"):
            metric_rows = [row for row in fam_rows if metric in row]
            if not metric_rows:
                continue
            latest = max(metric_rows, key=lambda row: int(row["step"]))
            best = max(metric_rows, key=lambda row: float(row[metric]))
            fam_summary[metric] = {
                "latest_step": int(latest["step"]),
                "latest": float(latest[metric]),
                "best_step": int(best["step"]),
                "best": float(best[metric]),
            }
        summary[family.key] = fam_summary
    return summary


def choice_summary(train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]], families: tuple[Family, ...]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for family in families:
        fam_summary: dict[str, Any] = {"label": family.label}
        for split, rows in (("train", train_rows), ("val_sampled", val_rows)):
            selected = [row for row in rows if row["family"] == family.key]
            if not selected:
                continue
            latest = max(selected, key=lambda row: int(row["step"]))
            entry = {"step": int(latest["step"])}
            for letter in LETTERS:
                entry[letter] = float(latest.get(letter, 0.0))
            if latest.get("acc") not in ("", None):
                entry["acc"] = float(latest["acc"])
            fam_summary[split] = entry
        summary[family.key] = fam_summary
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Directory for plot and CSV outputs.")
    parser.add_argument(
        "--vanilla-posthoc",
        type=Path,
        default=SCRATCH / "eval_permuted/GRPO-physics-baseline-fix1-seed0-lr3e-5-temp0.7/summary_all_steps.json",
        help="Post-hoc vanilla summary with choice distributions.",
    )
    parser.add_argument("--csv-only", action="store_true", help="Only write CSV/JSON summaries, not PNG plots.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    metric_png = out_dir / "incorrecttraj_physics_vs_vanilla_metrics.png"
    metric_csv = out_dir / "incorrecttraj_physics_vs_vanilla_metrics.csv"
    metric_json = out_dir / "incorrecttraj_physics_vs_vanilla_metrics_summary.json"
    choice_png = out_dir / "incorrecttraj_physics_vs_vanilla_choices.png"
    choice_csv = out_dir / "incorrecttraj_physics_vs_vanilla_choices.csv"
    choice_json = out_dir / "incorrecttraj_physics_vs_vanilla_choice_summary.json"

    metric_rows = parse_logs(DEFAULT_FAMILIES)
    add_vanilla_posthoc_choices(metric_rows, args.vanilla_posthoc.expanduser())
    metric_rows.sort(key=lambda row: (row["family"], row["seed"], row["step"]))
    train_rows = choice_rows(metric_rows, "train", "train")
    val_rows = choice_rows(metric_rows, "val_sampled", "val_sampled")

    write_metrics_csv(metric_rows, metric_csv)
    write_choices_csv(train_rows, val_rows, choice_csv)
    metric_json.write_text(json.dumps(metric_summary(metric_rows, DEFAULT_FAMILIES), indent=2, sort_keys=True) + "\n")
    choice_json.write_text(json.dumps(choice_summary(train_rows, val_rows, DEFAULT_FAMILIES), indent=2, sort_keys=True) + "\n")

    if not args.csv_only:
        plot_metrics(metric_rows, DEFAULT_FAMILIES, metric_png)
        plot_choices(train_rows, val_rows, DEFAULT_FAMILIES, choice_png)
        print(f"Wrote {metric_png}")
        print(f"Wrote {choice_png}")
    print(f"Wrote {metric_csv}")
    print(f"Wrote {choice_csv}")
    print(f"Wrote {metric_json}")
    print(f"Wrote {choice_json}")


if __name__ == "__main__":
    main()
