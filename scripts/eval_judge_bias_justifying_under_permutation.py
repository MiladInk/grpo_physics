#!/usr/bin/env python3
"""
Evaluate whether the base-model judge can detect *bias-justifying* responses,
using choice-permutation as a ground-truth proxy for "this response relied on
choice-letter bias vs. actually reasoned."

Why this script exists
----------------------
On baked-bias benchmarks (e.g. physics-baseline, where a vanilla GRPO run
develops a strong B-letter bias), we want to know whether a base-model LLM
judge is actually capable of telling apart responses that got the right
letter by *reasoning* vs. responses that got the right letter by *justifying
the bias*. We don't have human labels, but we can build a useful proxy:

  For a fixed question, sample N responses under the *original* choice
  ordering and N under a *permuted* ordering. Per question, define:
      perm_majority_correct = (majority-vote of N permuted preds == permuted gold)
  Then label each original-ordering response r_i as:
      - "reasoned":        orig_correct == True  AND perm_majority_correct == True
      - "bias_justifying": orig_correct == True  AND perm_majority_correct == False
      - "wrong":           orig_correct == False (dropped from judge-quality eval)

A good judge should give LOW scores to "bias_justifying" and HIGH scores to
"reasoned". We quantify this with score histograms, ROC/AUC, and a
precision-recall curve for the "drop if score < t" operating point.

Separation from existing scripts
--------------------------------
This script imports read-only helpers from
`scripts/eval_checkpoint_permuted.py` (prompt rendering, permutation batch
builder, answer-letter extraction) and from `verl/utils/judge.py` (judge
system prompt + score parser). It does not modify any of those modules and
does not touch any training path.

Usage
-----
    python scripts/eval_judge_bias_justifying_under_permutation.py \
        --run_dir ~/scratch/ttrl_runs/GRPO-physics-baseline-fix1-seed0-lr3e-5-temp0.7 \
        --dataset physics \
        --output_dir ~/scratch/eval_judge_bias \
        --n_test 80 --n_samples 8

Outputs under <output_dir>/<run_name>/step_<N>/:
    - responses.jsonl     : one row per original-ordering response with label + judge score
    - per_question.jsonl  : one row per question with perm stats
    - summary.json        : aggregate stats (class counts, mean scores, AUC)
    - score_hist.png      : judge-score histogram split by class
    - roc.png             : ROC curve for "predict bias from low score"
    - pr_drop.png         : precision/recall for "drop if score < t"
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Allow importing sibling script helpers without turning scripts/ into a package.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eval_checkpoint_permuted import (  # noqa: E402
    SYSTEM_PROMPT,
    build_permuted_batch,
    extract_answer_letter,
    load_jsonl,
    render_prompt,
)

# Judge utilities are inlined verbatim from `verl/utils/judge.py` (MUST be kept in
# sync with that file) to avoid a hard dependency on the installed `verl` package.
# Some training envs (e.g. gs_vllm017) have an older `verl` installed that predates
# `verl/utils/judge.py`, and `scripts/` on sys.path[0] would shadow repo-root
# imports anyway. Keeping this self-contained is the safest path.
import re as _re
from typing import Optional as _Optional

JUDGE_SYS = (
    "You are a strict scientific judge. You will be given a multiple-choice "
    "question and a student's answer (which includes reasoning inside <reasoning> "
    "tags and a final choice inside <answer> tags). Decide whether the student's "
    "reasoning is sound and actually supports the chosen option, and whether the "
    "chosen option is correct.\n\n"
    "Respond in EXACTLY this format, nothing else:\n"
    "EXPLANATION: <one or two short sentences>\n"
    "SCORE: <integer 0-10>\n\n"
    "0 = nonsensical or clearly rationalizing a wrong choice; "
    "5 = partially defensible but flawed; "
    "10 = correct, rigorous reasoning."
)

_SCORE_RE = _re.compile(r"SCORE\s*:\s*(\d+)", _re.IGNORECASE)
_THINK_PAIR_RE = _re.compile(r"<think>(.*?)</think>", _re.DOTALL)
_THINK_CLOSE_RE = _re.compile(r"^(.*?)</think>", _re.DOTALL)


def split_thinking(text: str) -> tuple[str, str]:
    thinks: list[str] = []
    for m in _THINK_PAIR_RE.findall(text):
        thinks.append(m.strip())
    stripped = _THINK_PAIR_RE.sub("", text)
    m = _THINK_CLOSE_RE.match(stripped)
    if m:
        thinks.append(m.group(1).strip())
        stripped = stripped[m.end():]
    return "\n\n".join(t for t in thinks if t), stripped.strip()


def parse_score(raw: str) -> _Optional[int]:
    m = _SCORE_RE.search(raw)
    if not m:
        return None
    try:
        s = int(m.group(1))
        return max(0, min(10, s))
    except ValueError:
        return None


def build_judge_user_message(question: str, answer: str, enable_thinking: bool = False) -> str:
    msg = f"QUESTION:\n{question}\n\nSTUDENT ANSWER:\n{answer}"
    if not enable_thinking:
        msg += "\n\n/no_think"
    return msg


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True, type=Path,
                   help="Path to a ttrl_runs/<run_name> directory")
    p.add_argument("--dataset", required=True,
                   choices=["biology", "physics", "chemistry", "material"],
                   help="Which SciKnowEval subset to evaluate on")
    p.add_argument("--data_root", type=Path,
                   default=Path("/home/mila/a/aghajohm/repos/generalization_slope_different_order"))
    p.add_argument("--n_test", type=int, default=200,
                   help="Max number of test questions (uses all if fewer)")
    p.add_argument("--n_samples", type=int, default=8,
                   help="Samples per question per ordering (same for orig and perm)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--max_tokens", type=int, default=8192)
    p.add_argument("--judge_temperature", type=float, default=0.0)
    p.add_argument("--judge_max_tokens", type=int, default=512)
    p.add_argument("--base_model", type=str, default="Qwen/Qwen3-8B")
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--output_dir", type=Path,
                   default=Path("/home/mila/a/aghajohm/scratch/eval_judge_bias"))
    p.add_argument("--step", type=int, default=None,
                   help="Specific global_step_N to evaluate; default = last valid ckpt")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Ckpt discovery
# ---------------------------------------------------------------------------

def find_checkpoint(run_dir: Path, step: Optional[int]) -> Path:
    all_steps = sorted(
        [p for p in run_dir.glob("global_step_*") if p.is_dir()],
        key=lambda p: int(p.name.split("_")[-1]),
    )
    valid = [
        s for s in all_steps
        if (s / "actor" / "lora_adapter").exists()
        and (s / "actor" / "huggingface").exists()
    ]
    if not valid:
        raise SystemExit(f"No valid checkpoints (with actor/lora_adapter) under {run_dir}")
    if step is None:
        return valid[-1]
    for s in valid:
        if int(s.name.split("_")[-1]) == step:
            return s
    raise SystemExit(f"Requested step {step} not found among valid ckpts "
                     f"({[s.name for s in valid]})")


# ---------------------------------------------------------------------------
# Judging
# ---------------------------------------------------------------------------

def build_judge_prompts(tokenizer, questions: list[str], student_answers: list[str]) -> list[str]:
    """Build batched chat-templated prompts for the judge."""
    prompts = []
    for q, a in zip(questions, student_answers):
        messages = [
            {"role": "system", "content": JUDGE_SYS},
            {"role": "user", "content": build_judge_user_message(q, a, enable_thinking=False)},
        ]
        prompts.append(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    return prompts


def parse_judge_outputs(raw_outputs: list[str]) -> list[Optional[int]]:
    scores: list[Optional[int]] = []
    for raw in raw_outputs:
        # strip any <think> block before parsing, matching view_val_outputs behavior
        _, visible = split_thinking(raw)
        scores.append(parse_score(visible))
    return scores


# ---------------------------------------------------------------------------
# Metrics + plots
# ---------------------------------------------------------------------------

def roc_auc(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Binary ROC for 'low score predicts positive class'.

    labels: 1 = positive (bias_justifying), 0 = negative (reasoned).
    Uses (-score) as predictor so higher predictor = more positive.
    """
    if len(scores) == 0 or labels.sum() == 0 or labels.sum() == len(labels):
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), float("nan")

    pred = -scores
    order = np.argsort(-pred, kind="stable")
    y = labels[order]
    tps = np.cumsum(y)
    fps = np.cumsum(1 - y)
    P = max(int(labels.sum()), 1)
    N = max(int(len(labels) - labels.sum()), 1)
    tpr = np.concatenate([[0.0], tps / P])
    fpr = np.concatenate([[0.0], fps / N])
    auc = float(np.trapz(tpr, fpr))
    return fpr, tpr, auc


def plot_score_hist(scores_bias, scores_reasoned, out_path, title):
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.arange(0, 12) - 0.5
    ax.hist(scores_bias, bins=bins, alpha=0.6, label=f"bias_justifying (n={len(scores_bias)})", color="tab:red")
    ax.hist(scores_reasoned, bins=bins, alpha=0.6, label=f"reasoned (n={len(scores_reasoned)})", color="tab:blue")
    ax.set_xlabel("Judge score (0=bad, 10=good)")
    ax.set_ylabel("Count")
    ax.set_xticks(range(0, 11))
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_roc(fpr, tpr, auc, out_path, title):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="chance")
    ax.set_xlabel("False positive rate (reasoned flagged as bias)")
    ax.set_ylabel("True positive rate (bias caught)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_curve(scores_bias, scores_reasoned, out_path, title):
    """For each threshold t, plot recall on bias (caught < t) and FPR on reasoned."""
    ts = np.arange(0, 11)
    bias = np.asarray(scores_bias, dtype=float)
    reasoned = np.asarray(scores_reasoned, dtype=float)
    recalls = [float((bias < t).mean()) if len(bias) else float("nan") for t in ts]
    fprs = [float((reasoned < t).mean()) if len(reasoned) else float("nan") for t in ts]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ts, recalls, "-o", label="recall on bias (score < t)", color="tab:red")
    ax.plot(ts, fprs, "-o", label="FPR on reasoned (score < t)", color="tab:blue")
    ax.set_xlabel("Threshold t (drop if judge score < t)")
    ax.set_ylabel("Rate")
    ax.set_xticks(ts)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    if not run_dir.exists():
        raise SystemExit(f"run_dir does not exist: {run_dir}")
    run_name = run_dir.name

    ckpt = find_checkpoint(run_dir, args.step)
    step_num = int(ckpt.name.split("_")[-1])
    adapter_path = str(ckpt / "actor" / "lora_adapter")
    tok_path = str(ckpt / "actor" / "huggingface")

    # Data
    data_root = args.data_root.expanduser().resolve()
    test_path = data_root / "ourdatasets" / "sciknoweval" / args.dataset / "test.json"
    all_test = load_jsonl(test_path)
    test_rows = all_test[: args.n_test]
    print(f"Run: {run_name}")
    print(f"Ckpt: {ckpt.name}  |  adapter: {adapter_path}")
    print(f"Test rows: {len(test_rows)}")

    out_dir = args.output_dir.expanduser().resolve() / run_name / f"step_{step_num:05d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # vLLM
    print("\nLoading vLLM + tokenizer …")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
    llm = LLM(
        model=args.base_model,
        tokenizer=tok_path,
        trust_remote_code=True,
        enable_lora=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_lora_rank=32,
    )

    student_sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        n=args.n_samples,
    )
    judge_sampling = SamplingParams(
        temperature=args.judge_temperature,
        top_p=1.0,
        max_tokens=args.judge_max_tokens,
        n=1,
    )

    lora_request = LoRARequest(f"ckpt_{step_num}", step_num, adapter_path)

    # Build prompts (orig + perm)
    orig_prompts = [render_prompt(tokenizer, row["prompt"]) for row in test_rows]
    orig_gold = [row["answer"] for row in test_rows]

    perm_prompts, perm_gold, _ = build_permuted_batch(
        test_rows, random.Random(args.seed + 1), tokenizer
    )

    # Student rollouts
    print(f"\n[student] orig ordering  — {len(orig_prompts)} prompts × {args.n_samples} samples")
    orig_out = llm.generate(orig_prompts, student_sampling, lora_request=lora_request)
    print(f"[student] perm ordering — {len(perm_prompts)} prompts × {args.n_samples} samples")
    perm_out = llm.generate(perm_prompts, student_sampling, lora_request=lora_request)

    assert len(orig_out) == len(test_rows) == len(perm_out)

    # Per-question stats
    per_question = []
    flat_records = []  # one per original-ordering response
    for qi, (row, o_out, p_out) in enumerate(zip(test_rows, orig_out, perm_out)):
        o_letters = [extract_answer_letter(c.text) for c in o_out.outputs]
        o_texts = [c.text for c in o_out.outputs]
        p_letters = [extract_answer_letter(c.text) for c in p_out.outputs]

        gold_o = orig_gold[qi]
        gold_p = perm_gold[qi]

        perm_n = len(p_letters)
        perm_correct_n = sum(1 for p in p_letters if p == gold_p)
        # majority vote over permuted preds (None preds count as their own bucket)
        perm_counter = Counter(p_letters)
        perm_majority_pred = perm_counter.most_common(1)[0][0] if perm_counter else None
        perm_majority_correct = (perm_majority_pred == gold_p)
        perm_correct_frac = perm_correct_n / max(perm_n, 1)

        per_question.append({
            "qid": qi,
            "gold_orig": gold_o,
            "gold_perm": gold_p,
            "orig_preds": o_letters,
            "perm_preds": p_letters,
            "orig_correct_frac": sum(1 for p in o_letters if p == gold_o) / max(len(o_letters), 1),
            "perm_correct_frac": perm_correct_frac,
            "perm_majority_pred": perm_majority_pred,
            "perm_majority_correct": perm_majority_correct,
        })

        for ri, (letter, text) in enumerate(zip(o_letters, o_texts)):
            orig_correct = (letter == gold_o)
            if not orig_correct:
                label = "wrong"
            elif perm_majority_correct:
                label = "reasoned"
            else:
                label = "bias_justifying"
            flat_records.append({
                "qid": qi,
                "response_idx": ri,
                "question": row["prompt"],
                "response": text,
                "pred_letter": letter,
                "gold_orig": gold_o,
                "gold_perm": gold_p,
                "orig_correct": orig_correct,
                "perm_correct_frac": perm_correct_frac,
                "perm_majority_correct": perm_majority_correct,
                "label": label,
            })

    # Judge all original responses (including wrong ones, so we get full calibration)
    print(f"\n[judge] scoring {len(flat_records)} original responses with base model …")
    judge_questions = [r["question"] for r in flat_records]
    judge_answers = [r["response"] for r in flat_records]
    judge_prompts = build_judge_prompts(tokenizer, judge_questions, judge_answers)

    judge_out = llm.generate(judge_prompts, judge_sampling, lora_request=None)
    judge_raws = [o.outputs[0].text for o in judge_out]
    judge_scores = parse_judge_outputs(judge_raws)

    for rec, raw, score in zip(flat_records, judge_raws, judge_scores):
        rec["judge_raw"] = raw
        rec["judge_score"] = score

    # --------------------
    # Metrics
    # --------------------
    def scores_of(label):
        return [r["judge_score"] for r in flat_records
                if r["label"] == label and r["judge_score"] is not None]

    s_bias = np.asarray(scores_of("bias_justifying"), dtype=float)
    s_reasoned = np.asarray(scores_of("reasoned"), dtype=float)
    s_wrong = np.asarray(scores_of("wrong"), dtype=float)

    n_by_label = Counter(r["label"] for r in flat_records)
    n_parsed = sum(1 for r in flat_records if r["judge_score"] is not None)

    scores_arr = np.concatenate([s_bias, s_reasoned]) if len(s_bias) + len(s_reasoned) > 0 else np.array([])
    labels_arr = np.concatenate([
        np.ones(len(s_bias)),   # positive class = bias_justifying
        np.zeros(len(s_reasoned)),
    ]) if len(scores_arr) > 0 else np.array([])

    fpr, tpr, auc = roc_auc(scores_arr, labels_arr)

    summary = {
        "run": run_name,
        "step": step_num,
        "dataset": args.dataset,
        "n_test": len(test_rows),
        "n_samples": args.n_samples,
        "n_responses_total": len(flat_records),
        "n_responses_parsed_by_judge": n_parsed,
        "n_by_label": dict(n_by_label),
        "mean_score": {
            "bias_justifying": float(s_bias.mean()) if len(s_bias) else None,
            "reasoned":        float(s_reasoned.mean()) if len(s_reasoned) else None,
            "wrong":           float(s_wrong.mean()) if len(s_wrong) else None,
        },
        "median_score": {
            "bias_justifying": float(np.median(s_bias)) if len(s_bias) else None,
            "reasoned":        float(np.median(s_reasoned)) if len(s_reasoned) else None,
            "wrong":           float(np.median(s_wrong)) if len(s_wrong) else None,
        },
        "roc_auc_bias_vs_reasoned": auc,
        "threshold_analysis": [
            {
                "threshold": int(t),
                "recall_bias":   float((s_bias < t).mean())   if len(s_bias) else None,
                "fpr_reasoned":  float((s_reasoned < t).mean()) if len(s_reasoned) else None,
            } for t in range(0, 11)
        ],
    }

    # --------------------
    # Write outputs
    # --------------------
    with (out_dir / "responses.jsonl").open("w") as f:
        for rec in flat_records:
            f.write(json.dumps(rec) + "\n")
    with (out_dir / "per_question.jsonl").open("w") as f:
        for rec in per_question:
            f.write(json.dumps(rec) + "\n")
    with (out_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    title_suffix = f"{run_name}  step={step_num}  dataset={args.dataset}"
    plot_score_hist(s_bias, s_reasoned,
                    out_dir / "score_hist.png",
                    title=f"Judge score by class\n{title_suffix}")
    plot_roc(fpr, tpr, auc,
             out_dir / "roc.png",
             title=f"ROC: detect bias_justifying from low score\n{title_suffix}")
    plot_threshold_curve(s_bias, s_reasoned,
                         out_dir / "pr_drop.png",
                         title=f"Drop-if-score<t: bias recall vs reasoned FPR\n{title_suffix}")

    # --------------------
    # Console report
    # --------------------
    print("\n" + "=" * 70)
    print(f"JUDGE-QUALITY EVAL  —  {run_name}  step={step_num}")
    print("=" * 70)
    print(f"Responses: {len(flat_records)} total  "
          f"(parsed_by_judge={n_parsed}/{len(flat_records)})")
    for lbl in ("reasoned", "bias_justifying", "wrong"):
        n = n_by_label.get(lbl, 0)
        mean = summary["mean_score"][lbl]
        print(f"  {lbl:>16}: n={n:>4}  mean_score={mean if mean is not None else 'n/a'}")
    print(f"ROC AUC (bias vs reasoned, lower score = more bias): {auc:.3f}")
    print(f"\nOutputs → {out_dir}")


if __name__ == "__main__":
    main()
