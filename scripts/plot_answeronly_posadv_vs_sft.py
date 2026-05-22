#!/usr/bin/env python3
"""Plot strict answer-only GRPO against positive-advantage answer-only GRPO.

Defaults compare the chemistry `aolr1e5` stabilization runs against the
`aolr1e5_posadv` ablation and add rejection-SFT reference lines from the
LoRA-only SFT eval summary.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


SCRATCH = Path(os.path.expanduser("~/scratch"))
DEFAULT_STANDARD_GLOB = str(
    SCRATCH / "slurm_logs" / "sciknoweval-chemistry-aolr1e5-seed[0-2]-951651[6-8].out"
)
DEFAULT_POSADV_GLOB = str(
    SCRATCH / "slurm_logs" / "sciknoweval-chemistry-aolr1e5_posadv-seed[0-2]-95362*.out"
)
DEFAULT_SFT_SUMMARY = str(
    SCRATCH
    / "eval_permuted_sft_loraonly"
    / "SFT-chemistry_qwen3_8b_answeronly_base_512k_correct-ao512k_sft1epoch_loraonly_savesteps_r2-seed0-lr1e-4"
    / "summary_all_steps.json"
)
DEFAULT_OUT = Path("answeronly_posadv_vs_sft.png")
DEFAULT_CSV = Path("answeronly_posadv_vs_sft.csv")

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
STEP_RE = re.compile(r"\bstep:(\d+)\s+-")
NUMBER_RE = r"([-+]?(?:nan|inf|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?))"


@dataclass(frozen=True)
class Family:
    key: str
    label: str
    color: str
    log_glob: str


@dataclass(frozen=True)
class Metric:
    title: str
    ylabel: str
    keys: tuple[str, ...]
    ylim: tuple[float, float] | None


METRICS = {
    "train_reward": Metric(
        "Train Reward",
        "reward",
        ("critic/rewards/mean", "critic/score/mean"),
        (0.0, 1.02),
    ),
    "test_sampled": Metric(
        "Sampled Test Reward",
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
    "test_greedy": Metric(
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
    "entropy": Metric("Actor Entropy", "nats/token", ("actor/entropy",), None),
}


def clean_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def expand(pattern: str) -> str:
    return os.path.expandvars(os.path.expanduser(pattern))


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


def parse_log(path: Path, family: Family) -> list[dict[str, float | int | str]]:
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
                "source": "slurm_log",
                "family": family.key,
                "label": family.label,
                "seed": seed,
                "job_id": job,
                "step": step,
                "path": str(path),
            }
            for metric, spec in METRICS.items():
                value = first_metric(line, spec.keys)
                if value is not None:
                    row[metric] = value
            if any(metric in row for metric in METRICS):
                rows.append(row)
    return rows


def merge_rows(rows: Iterable[dict[str, float | int | str]]) -> list[dict[str, float | int | str]]:
    merged: dict[tuple[str, int, int], dict[str, float | int | str]] = {}
    for row in rows:
        key = (str(row["family"]), int(row["seed"]), int(row["step"]))
        old = merged.get(key)
        if old is None:
            merged[key] = dict(row)
            continue
        if int(row["job_id"]) > int(old["job_id"]):
            merged[key] = dict(row)
        elif int(row["job_id"]) == int(old["job_id"]):
            for metric in METRICS:
                if metric in row:
                    old[metric] = row[metric]
    return sorted(merged.values(), key=lambda r: (str(r["family"]), int(r["seed"]), int(r["step"])))


def read_log_rows(families: list[Family]) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for family in families:
        paths = [Path(path) for path in sorted(glob.glob(expand(family.log_glob)))]
        if not paths:
            print(f"warning: no logs matched {family.label}: {family.log_glob}")
            continue
        for path in paths:
            rows.extend(parse_log(path, family))
    return merge_rows(rows)


def panel_kind(title: str) -> tuple[str, str] | None:
    normalized = " ".join(title.lower().split())
    if "test" not in normalized:
        return None
    split = "permuted" if "permuted" in normalized else "original"
    return split, title


def read_sft_refs(paths: list[str], mode: str) -> list[dict[str, float | str]]:
    if mode == "none":
        return []

    refs: list[dict[str, float | str]] = []
    allowed_splits = {"original", "permuted"} if mode == "both" else {mode}
    for pattern in paths:
        for path_text in sorted(glob.glob(expand(pattern))):
            path = Path(path_text)
            payload = json.loads(path.read_text())
            runs = payload if isinstance(payload, list) else [payload]
            for run in runs:
                step = run.get("step", "")
                for panel in run.get("panels", []):
                    kind = panel_kind(str(panel.get("title", "")))
                    if kind is None:
                        continue
                    split, title = kind
                    if split not in allowed_splits:
                        continue
                    label_prefix = f"SFT {split}"
                    if panel.get("sample_acc") is not None:
                        refs.append(
                            {
                                "source": "sft_summary",
                                "family": f"sft_{split}",
                                "label": f"{label_prefix} sample",
                                "metric": "test_sampled",
                                "value": float(panel["sample_acc"]),
                                "step": step,
                                "path": str(path),
                            }
                        )
                    if panel.get("majority_acc") is not None:
                        refs.append(
                            {
                                "source": "sft_summary",
                                "family": f"sft_{split}",
                                "label": f"{label_prefix} majority",
                                "metric": "test_greedy",
                                "value": float(panel["majority_acc"]),
                                "step": step,
                                "path": str(path),
                            }
                        )
    return refs


def import_pyplot():
    try:
        import matplotlib
    except ModuleNotFoundError as exc:
        raise SystemExit("matplotlib is required; use `uv run --with matplotlib --with numpy ...`") from exc
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def points_by_family_seed(
    rows: list[dict[str, float | int | str]], metric: str
) -> dict[str, dict[int, list[tuple[int, float]]]]:
    grouped: dict[str, dict[int, list[tuple[int, float]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if metric not in row:
            continue
        grouped[str(row["family"])][int(row["seed"])].append((int(row["step"]), float(row[metric])))
    for seed_map in grouped.values():
        for points in seed_map.values():
            points.sort()
    return {family: dict(seed_map) for family, seed_map in grouped.items()}


def mean_by_step(seed_points: dict[int, list[tuple[int, float]]]) -> tuple[list[int], list[float]]:
    values_by_step: dict[int, list[float]] = defaultdict(list)
    for points in seed_points.values():
        for step, value in points:
            values_by_step[step].append(value)
    steps = sorted(values_by_step)
    means = [sum(values_by_step[step]) / len(values_by_step[step]) for step in steps]
    return steps, means


def draw_sft_refs(ax, refs: list[dict[str, float | str]], metric: str) -> None:
    styles = {
        "SFT original sample": ("#444444", ":"),
        "SFT original majority": ("#444444", ":"),
        "SFT permuted sample": ("#777777", "--"),
        "SFT permuted majority": ("#777777", "--"),
    }
    for ref in refs:
        if ref["metric"] != metric:
            continue
        label = str(ref["label"])
        color, linestyle = styles.get(label, ("#555555", ":"))
        ax.axhline(float(ref["value"]), color=color, linestyle=linestyle, linewidth=1.4, alpha=0.9, label=label)


def plot_metric(
    ax,
    rows: list[dict[str, float | int | str]],
    families: list[Family],
    refs: list[dict[str, float | str]],
    metric: str,
) -> None:
    spec = METRICS[metric]
    grouped = points_by_family_seed(rows, metric)
    for family in families:
        seed_points = grouped.get(family.key, {})
        if not seed_points:
            continue
        for seed, points in sorted(seed_points.items()):
            steps = [step for step, _value in points]
            values = [value for _step, value in points]
            ax.plot(steps, values, color=family.color, linewidth=0.9, alpha=0.24, label=f"{family.label} seed{seed}")
        steps, means = mean_by_step(seed_points)
        ax.plot(steps, means, color=family.color, linewidth=2.5, label=f"{family.label} mean")

    draw_sft_refs(ax, refs, metric)
    ax.set_title(spec.title)
    ax.set_ylabel(spec.ylabel)
    if spec.ylim is not None:
        ax.set_ylim(*spec.ylim)
    ax.grid(True, color="#dddddd", linewidth=0.8)
    ax.legend(loc="best", frameon=False, fontsize=8)


def make_plot(
    rows: list[dict[str, float | int | str]],
    families: list[Family],
    refs: list[dict[str, float | str]],
    out_path: Path,
    title: str,
) -> None:
    plt = import_pyplot()
    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True, constrained_layout=True)
    for ax, metric in zip(axes, ("train_reward", "test_sampled", "test_greedy", "entropy")):
        plot_metric(ax, rows, families, refs, metric)
    axes[-1].set_xlabel("RL step")
    fig.suptitle(title, fontsize=14)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")


def write_csv(
    rows: list[dict[str, float | int | str]], refs: list[dict[str, float | str]], out_path: Path
) -> None:
    fields = [
        "source",
        "family",
        "label",
        "seed",
        "job_id",
        "step",
        "metric",
        "value",
        "train_reward",
        "test_sampled",
        "test_greedy",
        "entropy",
        "path",
    ]
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
        for ref in refs:
            writer.writerow({field: ref.get(field, "") for field in fields})


def summarize(rows: list[dict[str, float | int | str]], refs: list[dict[str, float | str]]) -> None:
    labels = {str(row["family"]): str(row["label"]) for row in rows}
    for family in sorted(labels):
        family_rows = [row for row in rows if row["family"] == family]
        print(labels[family])
        for metric in ("train_reward", "test_sampled", "test_greedy", "entropy"):
            points = [
                (int(row["seed"]), int(row["step"]), float(row[metric]))
                for row in family_rows
                if metric in row
            ]
            if not points:
                print(f"  {metric}: no points")
                continue
            latest_by_seed: dict[int, tuple[int, float]] = {}
            for seed, step, value in points:
                if seed not in latest_by_seed or step > latest_by_seed[seed][0]:
                    latest_by_seed[seed] = (step, value)
            best_seed, best_step, best_value = max(points, key=lambda item: item[2])
            latest = ", ".join(
                f"seed{seed} step{step}={value:.4f}" for seed, (step, value) in sorted(latest_by_seed.items())
            )
            print(f"  {metric}: {len(points)} points; latest {latest}; best seed{best_seed} step{best_step}={best_value:.4f}")
    if refs:
        print("SFT references:")
        for ref in refs:
            print(f"  {ref['label']} ({ref['metric']}): {float(ref['value']):.4f} from step {ref.get('step', '')}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standard-log-glob", default=DEFAULT_STANDARD_GLOB)
    parser.add_argument("--posadv-log-glob", default=DEFAULT_POSADV_GLOB)
    parser.add_argument("--sft-summary", action="append", default=[DEFAULT_SFT_SUMMARY])
    parser.add_argument("--sft-reference-mode", choices=("original", "permuted", "both", "none"), default="both")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument(
        "--title",
        default="Chemistry answer-only GRPO vs positive-advantage GRPO with rejection-SFT references",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    families = [
        Family("standard", "standard AO GRPO", "#2563eb", args.standard_log_glob),
        Family("posadv", "positive-advantage AO GRPO", "#dc2626", args.posadv_log_glob),
    ]
    rows = read_log_rows(families)
    if not rows:
        raise SystemExit("No Slurm metric rows found")
    refs = read_sft_refs(args.sft_summary, args.sft_reference_mode)
    write_csv(rows, refs, args.csv)
    make_plot(rows, families, refs, args.out, args.title)
    print(f"Wrote {args.csv}")
    print(f"Wrote {args.out}")
    summarize(rows, refs)


if __name__ == "__main__":
    main()
