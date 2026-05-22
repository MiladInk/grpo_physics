#!/usr/bin/env python3
"""Plot answer-only rejection-SFT training loss and checkpoint test accuracy.

Defaults target the LoRA-only all-step eval for:
`ao512k_sft1epoch_loraonly_savesteps_r2`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from pathlib import Path


SCRATCH = Path(os.path.expanduser("~/scratch"))
DEFAULT_SUMMARY = (
    SCRATCH
    / "eval_permuted_sft_loraonly_allsteps"
    / "SFT-chemistry_qwen3_8b_answeronly_base_512k_correct-ao512k_sft1epoch_loraonly_savesteps_r2-seed0-lr1e-4"
    / "summary_all_steps.json"
)
DEFAULT_TRAIN_LOG = SCRATCH / "slurm_logs" / "sft-chem-ao-loraonly-r2-9536252.out"
DEFAULT_OUT = Path("answeronly_sft_test_accuracy_curve.png")
DEFAULT_CSV = Path("answeronly_sft_test_accuracy_curve.csv")

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
STEP_RE = re.compile(r"\bstep:(\d+)\s+-")
NUMBER_RE = r"([-+]?(?:nan|inf|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?))"


def clean_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def expand_path(path: str | Path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(path))))


def extract_float(line: str, key: str) -> float | None:
    match = re.search(re.escape(key) + r":(?:np\.\w+\()?" + NUMBER_RE, line)
    if not match:
        return None
    value = float(match.group(1))
    return value if math.isfinite(value) else None


def extract_step(line: str) -> int | None:
    match = STEP_RE.search(line)
    return int(match.group(1)) if match else None


def panel_key(title: str) -> str | None:
    words = " ".join(title.lower().split())
    if "test" not in words:
        return None
    split = "perm" if "permuted" in words else "orig"
    return f"test_{split}"


def read_eval_rows(summary_path: Path) -> dict[int, dict[str, float | int | str]]:
    payload = json.loads(summary_path.read_text())
    runs = payload if isinstance(payload, list) else [payload]
    rows: dict[int, dict[str, float | int | str]] = {}

    for run in runs:
        step = int(run["step"])
        row: dict[str, float | int | str] = {
            "step": step,
            "run": str(run.get("run", "")),
            "dataset": str(run.get("dataset", "")),
            "prompt_mode": str(run.get("prompt_mode", "")),
            "n_test": int(run.get("n_test", 0) or 0),
            "n_samples": int(run.get("n_samples", 0) or 0),
            "summary_path": str(summary_path),
        }
        for panel in run.get("panels", []):
            key = panel_key(str(panel.get("title", "")))
            if key is None:
                continue
            if panel.get("sample_acc") is not None:
                row[f"{key}_sample_acc"] = float(panel["sample_acc"])
            if panel.get("majority_acc") is not None:
                row[f"{key}_majority_acc"] = float(panel["majority_acc"])
        rows[step] = row
    return rows


def read_train_rows(train_log: Path) -> dict[int, dict[str, float | int | str]]:
    if not train_log.exists():
        return {}

    rows: dict[int, dict[str, float | int | str]] = {}
    with train_log.open(errors="ignore") as handle:
        for raw_line in handle:
            if "train/loss:" not in raw_line:
                continue
            line = clean_ansi(raw_line)
            step = extract_step(line)
            if step is None:
                continue
            row: dict[str, float | int | str] = {"step": step, "train_log": str(train_log)}
            for out_key, log_key in (
                ("train_loss", "train/loss"),
                ("train_lr", "train/lr"),
                ("train_grad_norm", "train/grad_norm"),
                ("train_mfu", "train/mfu"),
                ("train_total_tokens_b", "train/total_tokens(B)"),
            ):
                value = extract_float(line, log_key)
                if value is not None:
                    row[out_key] = value
            rows[step] = row
    return rows


def merge_rows(
    eval_rows: dict[int, dict[str, float | int | str]],
    train_rows: dict[int, dict[str, float | int | str]],
) -> list[dict[str, float | int | str]]:
    steps = sorted(set(eval_rows) | set(train_rows))
    rows: list[dict[str, float | int | str]] = []
    for step in steps:
        row: dict[str, float | int | str] = {"step": step}
        row.update(train_rows.get(step, {}))
        row.update(eval_rows.get(step, {}))
        rows.append(row)
    return rows


def import_pyplot():
    try:
        import matplotlib
    except ModuleNotFoundError as exc:
        raise SystemExit("matplotlib is required; use `uv run --with matplotlib --with numpy ...`") from exc

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def series(rows: list[dict[str, float | int | str]], key: str) -> tuple[list[int], list[float]]:
    points = [(int(row["step"]), float(row[key])) for row in rows if key in row and row[key] != ""]
    points.sort()
    return [step for step, _ in points], [value for _, value in points]


def make_plot(rows: list[dict[str, float | int | str]], out_path: Path, title: str) -> None:
    plt = import_pyplot()
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, constrained_layout=True)

    ax = axes[0]
    for key, label, color, linestyle in (
        ("test_orig_sample_acc", "test original sample", "#2563eb", "-"),
        ("test_orig_majority_acc", "test original majority", "#2563eb", "--"),
        ("test_perm_sample_acc", "test permuted sample", "#dc2626", "-"),
        ("test_perm_majority_acc", "test permuted majority", "#dc2626", "--"),
    ):
        steps, values = series(rows, key)
        if steps:
            ax.plot(steps, values, color=color, linestyle=linestyle, marker="o", linewidth=2.0, label=label)
    ax.set_ylabel("accuracy")
    ax.set_ylim(0.35, 0.78)
    ax.set_title("Checkpoint Test Accuracy")
    ax.grid(True, color="#dddddd", linewidth=0.8)
    ax.legend(loc="best", frameon=False)

    ax = axes[1]
    steps, losses = series(rows, "train_loss")
    if steps:
        ax.plot(steps, losses, color="#111111", linewidth=1.5, alpha=0.85, label="train loss")
        ax.set_yscale("log")
    ax.set_ylabel("train loss (log)")
    ax.set_title("SFT Train Loss")
    ax.grid(True, color="#dddddd", linewidth=0.8)

    lr_steps, lrs = series(rows, "train_lr")
    if lr_steps:
        lr_ax = ax.twinx()
        lr_ax.plot(lr_steps, lrs, color="#16a34a", linewidth=1.2, alpha=0.65, label="LR")
        lr_ax.set_ylabel("learning rate")
        lines, labels = ax.get_legend_handles_labels()
        lr_lines, lr_labels = lr_ax.get_legend_handles_labels()
        ax.legend(lines + lr_lines, labels + lr_labels, loc="best", frameon=False)
    else:
        ax.legend(loc="best", frameon=False)

    axes[-1].set_xlabel("SFT step")
    fig.suptitle(title, fontsize=14)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")


def write_csv(rows: list[dict[str, float | int | str]], out_path: Path) -> None:
    fields = [
        "step",
        "train_loss",
        "train_lr",
        "train_grad_norm",
        "train_mfu",
        "train_total_tokens_b",
        "test_orig_sample_acc",
        "test_orig_majority_acc",
        "test_perm_sample_acc",
        "test_perm_majority_acc",
        "run",
        "dataset",
        "prompt_mode",
        "n_test",
        "n_samples",
        "summary_path",
        "train_log",
    ]
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def summarize(rows: list[dict[str, float | int | str]]) -> None:
    for key, label in (
        ("test_orig_sample_acc", "test original sample"),
        ("test_orig_majority_acc", "test original majority"),
        ("test_perm_sample_acc", "test permuted sample"),
        ("test_perm_majority_acc", "test permuted majority"),
    ):
        points = [(int(row["step"]), float(row[key])) for row in rows if key in row]
        if not points:
            print(f"{label}: no points")
            continue
        latest_step, latest_value = max(points, key=lambda item: item[0])
        best_step, best_value = max(points, key=lambda item: item[1])
        print(f"{label}: latest step {latest_step}={latest_value:.4f}; best step {best_step}={best_value:.4f}")

    losses = [(int(row["step"]), float(row["train_loss"])) for row in rows if "train_loss" in row]
    if losses:
        latest_step, latest_value = max(losses, key=lambda item: item[0])
        min_step, min_value = min(losses, key=lambda item: item[1])
        print(f"train loss: latest step {latest_step}={latest_value:.6g}; min step {min_step}={min_value:.6g}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY, help="All-step eval summary JSON.")
    parser.add_argument("--train-log", type=Path, default=DEFAULT_TRAIN_LOG, help="SFT Slurm .out log.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output PNG path.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Output CSV path.")
    parser.add_argument("--title", default="Answer-only rejection-SFT: test accuracy and train loss")
    parser.add_argument("--csv-only", action="store_true", help="Only write CSV; do not require matplotlib.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary_path = expand_path(args.summary)
    train_log = expand_path(args.train_log)

    eval_rows = read_eval_rows(summary_path)
    train_rows = read_train_rows(train_log)
    rows = merge_rows(eval_rows, train_rows)
    if not rows:
        raise SystemExit("No SFT rows found")

    csv_path = expand_path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(rows, csv_path)
    print(f"Wrote {csv_path}")

    if not args.csv_only:
        out_path = expand_path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        make_plot(rows, out_path, args.title)
        print(f"Wrote {out_path}")

    summarize(rows)


if __name__ == "__main__":
    main()
