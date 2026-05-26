#!/usr/bin/env python3
"""Plot active physics incorrect-trajectory v3 prompt-conditioned validation.

This focuses on the corrected v3 coefficient sweep submitted as jobs
9637244-9637248, with the historical vanilla physics GRPO run as a baseline.
It compares sampled validation under:

- neutral: the standard validation prompt logged as `val-sampled-*`
- correct_sound: the training/main prompt
- incorrect_pretend: the auxiliary incorrect prompt

Vanilla is plotted for neutral validation and training-health metrics only,
because no matching correct-sound/incorrect-pretend post-hoc eval exists in
the local artifacts.

Outputs:
- plots/incorrecttraj_v3_prompt_validation.png
- plots/incorrecttraj_v3_training_health.png
- plots/incorrecttraj_v3_correct_minus_neutral.png
- plots/incorrecttraj_v3_vanilla_neutral_vs_coef_correct.png
- plots/incorrecttraj_v3_train_reward_vs_eval_scatter.png
- plots/incorrecttraj_v3_prompt_validation.csv
- plots/incorrecttraj_v3_prompt_validation_summary.json
"""

from __future__ import annotations

import csv
import glob
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt


SCRATCH = Path("/home/mila/a/aghajohm/scratch")
OUT_DIR = Path("plots")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
FLOAT_RE = r"[-+]?(?:nan|inf|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"


@dataclass(frozen=True)
class Run:
    key: str
    label: str
    color: str
    log_path: Path
    run_dir: Path


@dataclass(frozen=True)
class SeriesStyle:
    key: str
    label: str
    color: str
    linestyle: str = "-"
    linewidth: float = 2.0
    alpha: float = 1.0
    marker: str | None = None


RUNS = (
    Run(
        "vanilla",
        "vanilla GRPO",
        "#111111",
        SCRATCH / "slurm_logs/physics-baseline-fix1-seed0-9244861.out",
        Path("__no_run_dir__"),
    ),
    Run(
        "c1p0",
        "coef=1.0",
        "#d62728",
        SCRATCH / "slurm_logs/sciknoweval-physics-incorrecttraj_v3_c1p0-seed0-9637244.out",
        SCRATCH / "ttrl_runs/GRPO-physics-incorrecttraj_v3_c1p0-seed0-lr3e-5-temp0.7",
    ),
    Run(
        "c0p3",
        "coef=0.3",
        "#ff7f0e",
        SCRATCH / "slurm_logs/sciknoweval-physics-incorrecttraj_v3_c0p3-seed0-9637245.out",
        SCRATCH / "ttrl_runs/GRPO-physics-incorrecttraj_v3_c0p3-seed0-lr3e-5-temp0.7",
    ),
    Run(
        "c0p1",
        "coef=0.1",
        "#1f77b4",
        SCRATCH / "slurm_logs/sciknoweval-physics-incorrecttraj_v3_c0p1-seed0-9637246.out",
        SCRATCH / "ttrl_runs/GRPO-physics-incorrecttraj_v3_c0p1-seed0-lr3e-5-temp0.7",
    ),
    Run(
        "c0p03",
        "coef=0.03",
        "#2ca02c",
        SCRATCH / "slurm_logs/sciknoweval-physics-incorrecttraj_v3_c0p03-seed0-9637247.out",
        SCRATCH / "ttrl_runs/GRPO-physics-incorrecttraj_v3_c0p03-seed0-lr3e-5-temp0.7",
    ),
    Run(
        "c0p01",
        "coef=0.01",
        "#9467bd",
        SCRATCH / "slurm_logs/sciknoweval-physics-incorrecttraj_v3_c0p01-seed0-9637248.out",
        SCRATCH / "ttrl_runs/GRPO-physics-incorrecttraj_v3_c0p01-seed0-lr3e-5-temp0.7",
    ),
)

VANILLA_LOG_GLOB = str(SCRATCH / "slurm_logs/physics-baseline-fix1-seed[0-2]-924486*.out")
VANILLA_SEED_STYLES = (
    SeriesStyle("vanilla_s0", "vanilla seed0", "#666666", "--", 1.35, 0.9),
    SeriesStyle("vanilla_s1", "vanilla seed1", "#888888", "--", 1.35, 0.9),
    SeriesStyle("vanilla_s2", "vanilla seed2", "#aaaaaa", "--", 1.35, 0.9),
)
PLOT_STYLES = (
    SeriesStyle("vanilla", "vanilla mean", "#111111", "-", 2.7, 1.0),
    *VANILLA_SEED_STYLES,
    SeriesStyle("c1p0", "coef=1.0", "#d62728", "-", 2.0, 1.0),
    SeriesStyle("c0p3", "coef=0.3", "#ff7f0e", "-", 2.0, 1.0),
    SeriesStyle("c0p1", "coef=0.1", "#1f77b4", "-", 2.0, 1.0),
    SeriesStyle("c0p03", "coef=0.03", "#2ca02c", "-", 2.0, 1.0),
    SeriesStyle("c0p01", "coef=0.01", "#9467bd", "-", 2.0, 1.0),
)

PROMPTS = (
    ("neutral", "neutral", "val-sampled", "sampled"),
    ("correct_sound", "correct-sound", "val-sampled-correct_sound", "sampled-correct_sound"),
    ("incorrect_pretend", "incorrect-pretend", "val-sampled-incorrect_pretend", "sampled-incorrect_pretend"),
)

METRICS = {
    "train_reward": ("critic/rewards/mean", "critic/score/mean"),
    "train_invalid": ("train/choice_dist/invalid",),
    "response_mean": ("response_length/mean",),
    "response_max": ("response_length/max",),
    "response_clip": ("response_length/clip_ratio",),
    "entropy": ("actor/entropy",),
}


def clean(line: str) -> str:
    return ANSI_RE.sub("", line)


def extract_float(line: str, key: str) -> float | None:
    match = re.search(
        re.escape(key) + r"\s*[:=]\s*(?:np\.[A-Za-z0-9_]+\()?\s*(" + FLOAT_RE + r")",
        line,
    )
    if not match:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def first_float(line: str, keys: tuple[str, ...]) -> float | None:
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


def parse_vanilla_rows(rows_by_key: dict[tuple[str, int], dict[str, object]]) -> None:
    per_seed: dict[tuple[int, int], dict[str, object]] = {}
    seed_labels = {0: "vanilla seed0", 1: "vanilla seed1", 2: "vanilla seed2"}
    for path_str in sorted(glob.glob(VANILLA_LOG_GLOB)):
        path = Path(path_str)
        seed_match = re.search(r"seed(\d+)", path.name)
        seed = int(seed_match.group(1)) if seed_match else 0
        with path.open(errors="ignore") as handle:
            for raw_line in handle:
                if "step:" not in raw_line and "training/global_step" not in raw_line:
                    continue
                line = clean(raw_line)
                step = extract_step(line)
                if step is None:
                    continue
                row = per_seed.setdefault((seed, step), {"step": step, "source": str(path)})
                for metric, keys in METRICS.items():
                    value = first_float(line, keys)
                    if value is not None:
                        row[metric] = value
                neutral_acc = first_float(
                    line,
                    (
                        "val-sampled-core/sciknoweval/acc/mean@4",
                        "val-sampled-aux/sciknoweval/acc/mean@4",
                        "val-sampled-aux/sciknoweval/reward/mean@4",
                        "val-sampled-aux/sciknoweval/score/mean@4",
                    ),
                )
                if neutral_acc is not None:
                    row["neutral_acc"] = neutral_acc
                neutral_invalid = first_float(
                    line,
                    (
                        "val-sampled-aux/choice_dist/invalid",
                        "val-sampled-core/choice_dist/invalid",
                    ),
                )
                if neutral_invalid is not None:
                    row["neutral_invalid"] = neutral_invalid

    for (seed, step), item in per_seed.items():
        run_key = f"vanilla_s{seed}"
        row = {
            "run": run_key,
            "label": seed_labels.get(seed, run_key),
            "step": step,
            "source": item.get("source", ""),
        }
        for field, value in item.items():
            if field not in {"step", "source"}:
                row[field] = value
        rows_by_key[(run_key, step)] = row

    by_step: dict[int, list[dict[str, object]]] = {}
    for row in per_seed.values():
        by_step.setdefault(int(row["step"]), []).append(row)

    for step, seed_rows in by_step.items():
        row: dict[str, object] = {
            "run": "vanilla",
            "label": "vanilla GRPO",
            "step": step,
            "source": ";".join(str(item.get("source", "")) for item in seed_rows),
        }
        fields = set().union(*(set(item) for item in seed_rows)) - {"step", "source"}
        for field in fields:
            values = [float(item[field]) for item in seed_rows if field in item]
            if values:
                row[field] = sum(values) / len(values)
        rows_by_key[("vanilla", step)] = row


def parse_rows() -> list[dict[str, object]]:
    rows_by_key: dict[tuple[str, int], dict[str, object]] = {}
    parse_vanilla_rows(rows_by_key)
    for run in RUNS:
        if run.key == "vanilla":
            continue
        if not run.log_path.exists():
            continue
        with run.log_path.open(errors="ignore") as handle:
            for raw_line in handle:
                if "step:" not in raw_line and "training/global_step" not in raw_line:
                    continue
                line = clean(raw_line)
                step = extract_step(line)
                if step is None:
                    continue
                row = rows_by_key.setdefault(
                    (run.key, step),
                    {
                        "run": run.key,
                        "label": run.label,
                        "step": step,
                        "source": str(run.log_path),
                    },
                )
                for metric, keys in METRICS.items():
                    value = first_float(line, keys)
                    if value is not None:
                        row[metric] = value

                for prompt_key, _prompt_label, prefix, _dump_dir in PROMPTS:
                    acc = first_float(
                        line,
                        (
                            f"{prefix}-core/sciknoweval/acc/mean@4",
                            f"{prefix}-aux/sciknoweval/acc/mean@4",
                            f"{prefix}-aux/sciknoweval/reward/mean@4",
                            f"{prefix}-aux/sciknoweval/score/mean@4",
                        ),
                    )
                    if acc is not None:
                        row[f"{prompt_key}_acc"] = acc
                    invalid = first_float(
                        line,
                        (
                            f"{prefix}-aux/choice_dist/invalid",
                            f"{prefix}-core/choice_dist/invalid",
                        ),
                    )
                    if invalid is not None:
                        row[f"{prompt_key}_invalid"] = invalid

    for run in RUNS:
        for prompt_key, _prompt_label, _prefix, dump_dir in PROMPTS:
            val_dir = run.run_dir / "val_outputs" / dump_dir
            if not val_dir.exists():
                continue
            for path in sorted(val_dir.glob("*.jsonl"), key=lambda item: int(item.stem) if item.stem.isdigit() else -1):
                if not path.stem.isdigit():
                    continue
                step = int(path.stem)
                total = 0
                acc_total = 0.0
                invalid = 0
                with path.open(errors="ignore") as handle:
                    for raw_record in handle:
                        if not raw_record.strip():
                            continue
                        try:
                            record = json.loads(raw_record)
                        except json.JSONDecodeError:
                            continue
                        total += 1
                        score = record.get("acc", record.get("score", record.get("reward", 0.0)))
                        if isinstance(score, (int, float)):
                            acc_total += float(score)
                        pred = str(record.get("pred", "")).strip().upper()
                        if pred not in {"A", "B", "C", "D"}:
                            invalid += 1
                if total == 0:
                    continue
                row = rows_by_key.setdefault(
                    (run.key, step),
                    {
                        "run": run.key,
                        "label": run.label,
                        "step": step,
                        "source": str(run.log_path),
                    },
                )
                row[f"{prompt_key}_acc"] = acc_total / total
                row[f"{prompt_key}_invalid"] = invalid / total
                row[f"{prompt_key}_dump_source"] = str(path)

    return sorted(rows_by_key.values(), key=lambda row: (str(row["run"]), int(row["step"])))


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    fields = [
        "run",
        "label",
        "step",
        "train_reward",
        "train_invalid",
        "response_mean",
        "response_max",
        "response_clip",
        "entropy",
        "neutral_acc",
        "neutral_invalid",
        "correct_sound_acc",
        "correct_sound_invalid",
        "incorrect_pretend_acc",
        "incorrect_pretend_invalid",
        "source",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def series(rows: list[dict[str, object]], run_key: str, field: str) -> tuple[list[int], list[float]]:
    points = [
        (int(row["step"]), float(row[field]))
        for row in rows
        if row.get("run") == run_key and row.get(field) not in (None, "")
    ]
    points.sort()
    return [p[0] for p in points], [p[1] for p in points]


def gap_series(rows: list[dict[str, object]], run_key: str) -> tuple[list[int], list[float]]:
    points = [
        (int(row["step"]), float(row["correct_sound_acc"]) - float(row["neutral_acc"]))
        for row in rows
        if row.get("run") == run_key
        and row.get("correct_sound_acc") not in (None, "")
        and row.get("neutral_acc") not in (None, "")
    ]
    points.sort()
    return [p[0] for p in points], [p[1] for p in points]


def plot_validation(rows: list[dict[str, object]], path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(18, 8), sharex=False)
    for col, (prompt_key, prompt_label, _prefix, _dump_dir) in enumerate(PROMPTS):
        ax_acc = axes[0, col]
        ax_inv = axes[1, col]
        for style in PLOT_STYLES:
            xs, ys = series(rows, style.key, f"{prompt_key}_acc")
            if xs:
                ax_acc.plot(
                    xs,
                    ys,
                    marker=style.marker,
                    linestyle=style.linestyle,
                    linewidth=style.linewidth,
                    markersize=3,
                    color=style.color,
                    alpha=style.alpha,
                    label=style.label,
                )
            xs, ys = series(rows, style.key, f"{prompt_key}_invalid")
            if xs:
                ax_inv.plot(
                    xs,
                    ys,
                    marker=style.marker,
                    linestyle=style.linestyle,
                    linewidth=style.linewidth,
                    markersize=3,
                    color=style.color,
                    alpha=style.alpha,
                    label=style.label,
                )
        ax_acc.set_title(f"{prompt_label} validation accuracy")
        ax_acc.set_ylim(0, 1)
        ax_acc.grid(alpha=0.25)
        ax_inv.set_title(f"{prompt_label} invalid fraction")
        ax_inv.set_ylim(0, 1)
        ax_inv.grid(alpha=0.25)
        ax_inv.set_xlabel("train step")
        if col == 0:
            ax_acc.set_ylabel("sampled mean@4 acc")
            ax_inv.set_ylabel("invalid fraction")
    axes[0, 2].legend(loc="lower left", fontsize=9)
    fig.suptitle("Physics incorrect-trajectory v3: prompt-conditioned validation", y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_correct_minus_neutral(rows: list[dict[str, object]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for style in PLOT_STYLES:
        if style.key.startswith("vanilla"):
            continue
        xs, ys = gap_series(rows, style.key)
        if xs:
            ax.plot(
                xs,
                ys,
                linestyle=style.linestyle,
                linewidth=style.linewidth,
                color=style.color,
                alpha=style.alpha,
                label=style.label,
            )
    ax.axhline(0, color="#333333", linewidth=1, alpha=0.7)
    ax.set_title("Physics incorrect-trajectory v3: correct-sound minus neutral validation accuracy")
    ax.set_xlabel("train step")
    ax.set_ylabel("correct_sound acc - neutral acc")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_vanilla_neutral_vs_coef_correct(rows: list[dict[str, object]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for style in PLOT_STYLES:
        field = "neutral_acc" if style.key.startswith("vanilla") else "correct_sound_acc"
        xs, ys = series(rows, style.key, field)
        if xs:
            ax.plot(
                xs,
                ys,
                linestyle=style.linestyle,
                linewidth=style.linewidth,
                color=style.color,
                alpha=style.alpha,
                label=style.label,
            )
    ax.set_title("Physics validation: vanilla neutral vs coefficient correct-sound")
    ax.set_xlabel("train step")
    ax.set_ylabel("sampled mean@4 accuracy")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_train_reward_vs_eval_scatter(rows: list[dict[str, object]], path: Path) -> None:
    marker_by_key = {
        "vanilla": "o",
        "vanilla_s0": "v",
        "vanilla_s1": "<",
        "vanilla_s2": ">",
        "c0p01": "^",
        "c0p03": "s",
        "c0p1": "D",
        "c0p3": "P",
        "c1p0": "X",
    }
    fig, ax = plt.subplots(figsize=(10, 6))
    for style in PLOT_STYLES:
        if style.key == "vanilla":
            continue
        eval_field = "neutral_acc" if style.key.startswith("vanilla") else "correct_sound_acc"
        points = [
            (
                int(row["step"]),
                float(row["train_reward"]),
                float(row[eval_field]),
            )
            for row in rows
            if row.get("run") == style.key
            and row.get("train_reward") not in (None, "")
            and row.get(eval_field) not in (None, "")
        ]
        if not points:
            continue
        points.sort()
        steps, rewards, evals = zip(*points, strict=True)
        ax.scatter(
            rewards,
            evals,
            color=style.color,
            marker=marker_by_key.get(style.key, "o"),
            s=8 if style.key == "vanilla" else 6,
            linewidths=0,
            alpha=1.0,
            label=style.label,
        )

    ax.set_title("Physics train reward vs validation accuracy")
    ax.set_xlabel("train reward (vanilla: neutral; coef: correct-sound)")
    ax.set_ylabel("validation accuracy (vanilla: neutral; coef: correct-sound)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_training(rows: list[dict[str, object]], path: Path) -> None:
    panels = (
        ("train_reward", "train reward", (0, 1)),
        ("train_invalid", "train invalid", (0, 1)),
        ("response_mean", "response mean tokens", None),
        ("response_max", "response max tokens", (0, 8500)),
        ("response_clip", "response clip fraction", (0, 1)),
        ("entropy", "actor entropy", None),
    )
    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    for ax, (field, title, ylim) in zip(axes.flat, panels, strict=True):
        for style in PLOT_STYLES:
            xs, ys = series(rows, style.key, field)
            if xs:
                ax.plot(
                    xs,
                    ys,
                    linestyle=style.linestyle,
                    linewidth=style.linewidth,
                    color=style.color,
                    alpha=style.alpha,
                    label=style.label,
                )
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.set_xlabel("train step")
        if ylim is not None:
            ax.set_ylim(*ylim)
    axes[0, 0].legend(loc="lower right", fontsize=9)
    fig.suptitle("Physics incorrect-trajectory v3: training health", y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    summary: dict[str, object] = {}
    for style in PLOT_STYLES:
        run_rows = [row for row in rows if row.get("run") == style.key]
        item: dict[str, object] = {}
        for field in (
            "train_reward",
            "train_invalid",
            "neutral_acc",
            "neutral_invalid",
            "correct_sound_acc",
            "correct_sound_invalid",
            "incorrect_pretend_acc",
            "incorrect_pretend_invalid",
            "response_mean",
            "response_max",
            "entropy",
        ):
            vals = [(int(row["step"]), float(row[field])) for row in run_rows if field in row]
            if vals:
                item[field] = {"latest": vals[-1], "best": max(vals, key=lambda p: p[1])}
        if item:
            summary[style.key] = item
    return summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = parse_rows()
    csv_path = OUT_DIR / "incorrecttraj_v3_prompt_validation.csv"
    validation_path = OUT_DIR / "incorrecttraj_v3_prompt_validation.png"
    training_path = OUT_DIR / "incorrecttraj_v3_training_health.png"
    gap_path = OUT_DIR / "incorrecttraj_v3_correct_minus_neutral.png"
    mixed_path = OUT_DIR / "incorrecttraj_v3_vanilla_neutral_vs_coef_correct.png"
    scatter_path = OUT_DIR / "incorrecttraj_v3_train_reward_vs_eval_scatter.png"
    summary_path = OUT_DIR / "incorrecttraj_v3_prompt_validation_summary.json"
    write_csv(rows, csv_path)
    plot_validation(rows, validation_path)
    plot_training(rows, training_path)
    plot_correct_minus_neutral(rows, gap_path)
    plot_vanilla_neutral_vs_coef_correct(rows, mixed_path)
    plot_train_reward_vs_eval_scatter(rows, scatter_path)
    summary = summarize(rows)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {validation_path}")
    print(f"Wrote {training_path}")
    print(f"Wrote {gap_path}")
    print(f"Wrote {mixed_path}")
    print(f"Wrote {scatter_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
