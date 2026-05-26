#!/usr/bin/env python3
"""Evaluate base/chat models on the local ToolUse JSONL dataset."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import re
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_DATASET_PATH = PROJECT_ROOT / "ourdatasets" / "tooluse" / "test.json"
DEFAULT_OUTPUT_DIR = Path("/home/mila/a/aghajohm/scratch/tooluse_eval")
TOOLUSE_REWARD_PATH = PROJECT_ROOT / "verl" / "utils" / "reward_score" / "feedback" / "tooluse.py"

_tooluse_spec = importlib.util.spec_from_file_location("tooluse_reward", TOOLUSE_REWARD_PATH)
if _tooluse_spec is None or _tooluse_spec.loader is None:
    raise RuntimeError(f"Could not load ToolUse reward module from {TOOLUSE_REWARD_PATH}")
tooluse = importlib.util.module_from_spec(_tooluse_spec)
_tooluse_spec.loader.exec_module(tooluse)


@dataclass(frozen=True)
class ToolUseExample:
    subset_i: int
    row_i: int
    idx: Any
    prompt: str
    answer: str
    raw: dict[str, Any]


@dataclass
class SampleRecord:
    subset_i: int
    row_i: int
    idx: Any
    sample_i: int
    prompt: str
    rendered_prompt: str
    output: str
    gold: str
    score: float
    acc: float
    pred: str
    incorrect_format: int
    feedback: str
    finish_reason: str | None
    response_chars: int
    response_tokens: int | None


def sanitize_slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "item"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.expanduser().resolve().open() as f:
        return [json.loads(line) for line in f if line.strip()]


def load_examples(path: Path) -> list[ToolUseExample]:
    rows: list[ToolUseExample] = []
    for row_i, row in enumerate(load_jsonl(path)):
        prompt = row.get("prompt")
        answer = row.get("answer") or row.get("reward_model", {}).get("ground_truth")
        if not isinstance(prompt, str) or not isinstance(answer, str):
            continue
        rows.append(
            ToolUseExample(
                subset_i=-1,
                row_i=row_i,
                idx=row.get("idx", row_i),
                prompt=prompt,
                answer=answer,
                raw=row,
            )
        )
    if not rows:
        raise SystemExit(f"No usable rows with prompt/answer fields in {path}")
    return rows


def choose_subset(rows: list[ToolUseExample], n: int, mode: str, seed: int) -> list[ToolUseExample]:
    if n <= 0 or n >= len(rows):
        selected = rows
    elif mode == "first":
        selected = rows[:n]
    elif mode == "random":
        selected = random.Random(seed).sample(rows, n)
    else:
        raise ValueError(f"Unsupported subset mode: {mode!r}")
    return [
        ToolUseExample(
            subset_i=i,
            row_i=row.row_i,
            idx=row.idx,
            prompt=row.prompt,
            answer=row.answer,
            raw=row.raw,
        )
        for i, row in enumerate(selected)
    ]


def render_chat_prompt(tokenizer: Any, row: ToolUseExample, enable_thinking: bool) -> str:
    messages = [{"role": "user", "content": row.prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def majority_vote(preds: list[str]) -> str | None:
    if not preds:
        return None
    counts = Counter(preds)
    best_count = max(counts.values())
    for pred in preds:
        if counts[pred] == best_count:
            return pred
    return None


def summarize(records_by_question: list[list[SampleRecord]], n_samples: int) -> dict[str, Any]:
    flat = [record for group in records_by_question for record in group]
    total = len(flat)
    question_total = len(records_by_question)
    question_any_correct = [any(record.acc >= 1.0 for record in group) for group in records_by_question]
    majority_scores = []
    for group in records_by_question:
        majority_pred = majority_vote([record.pred for record in group])
        majority_scores.append(float(any(record.pred == majority_pred and record.acc >= 1.0 for record in group)))
    response_chars = [record.response_chars for record in flat]
    response_tokens = [record.response_tokens for record in flat if record.response_tokens is not None]
    finish_counts = Counter(record.finish_reason or "NA" for record in flat)

    metrics = {
        "questions": question_total,
        "samples_per_question": n_samples,
        "total_samples": total,
        "sample_accuracy": sum(record.acc for record in flat) / max(total, 1),
        "majority_accuracy": sum(majority_scores) / max(question_total, 1),
        f"pass_at_{n_samples}": sum(question_any_correct) / max(question_total, 1),
        "format_rate": sum(1 - record.incorrect_format for record in flat) / max(total, 1),
        "predicted_action_counts": dict(sorted(Counter(_action_key(record.pred) for record in flat).items())),
        "finish_reasons": dict(sorted(finish_counts.items())),
        "avg_response_chars": sum(response_chars) / max(len(response_chars), 1),
        "median_response_chars": statistics.median(response_chars) if response_chars else 0,
    }
    if response_tokens:
        metrics["avg_response_tokens"] = sum(response_tokens) / len(response_tokens)
        metrics["median_response_tokens"] = statistics.median(response_tokens)
    return metrics


def _action_key(prediction: str) -> str:
    match = re.search(r"Actions:\s*(\[.*?\])", prediction)
    return match.group(1) if match else "NA"


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def record_to_json(record: SampleRecord) -> dict[str, Any]:
    return {
        "subset_i": record.subset_i,
        "row_i": record.row_i,
        "idx": record.idx,
        "sample_i": record.sample_i,
        "prompt": record.prompt,
        "rendered_prompt": record.rendered_prompt,
        "output": record.output,
        "gold": record.gold,
        "score": record.score,
        "acc": record.acc,
        "pred": record.pred,
        "incorrect_format": record.incorrect_format,
        "feedback": record.feedback,
        "finish_reason": record.finish_reason,
        "response_chars": record.response_chars,
        "response_tokens": record.response_tokens,
    }


def write_outputs(out_dir: Path, records_by_question: list[list[SampleRecord]], summary: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    flat = [record for group in records_by_question for record in group]
    with (out_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    write_jsonl(out_dir / "responses.jsonl", [record_to_json(record) for record in flat])
    per_question = []
    for group in records_by_question:
        per_question.append(
            {
                "subset_i": group[0].subset_i,
                "row_i": group[0].row_i,
                "idx": group[0].idx,
                "gold": group[0].gold,
                "sample_accuracy": sum(record.acc for record in group) / max(len(group), 1),
                "pass": any(record.acc >= 1.0 for record in group),
                "preds": [record.pred for record in group],
                "prompt": group[0].prompt,
            }
        )
    write_jsonl(out_dir / "per_question.jsonl", per_question)


def evaluate(args: argparse.Namespace) -> tuple[list[list[SampleRecord]], dict[str, Any], Path]:
    data_path = args.dataset_path.expanduser().resolve()
    rows = load_examples(data_path)
    subset = choose_subset(rows, args.n_questions, args.subset_mode, args.seed)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = (
        args.output_dir.expanduser().resolve()
        / f"{sanitize_slug(data_path.parent.name)}_{sanitize_slug(data_path.stem)}_{sanitize_slug(args.model)}_seed{args.seed}_{stamp}"
    )

    print(f"Dataset: {data_path} ({len(rows)} rows, evaluating {len(subset)})", flush=True)
    print(f"Model: {args.model}", flush=True)
    print(f"Output dir: {out_dir}", flush=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = [render_chat_prompt(tokenizer, row, args.enable_thinking) for row in subset]

    if args.tensor_parallel_size > 0:
        tp_size = args.tensor_parallel_size
    else:
        import torch

        tp_size = max(torch.cuda.device_count(), 1)

    llm = LLM(
        model=args.model,
        tokenizer=args.model,
        trust_remote_code=True,
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        tensor_parallel_size=tp_size,
    )
    sampling_kwargs = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "n": args.n_samples,
        "seed": args.seed,
    }
    try:
        sampling_params = SamplingParams(**sampling_kwargs)
    except TypeError:
        sampling_kwargs.pop("seed", None)
        sampling_params = SamplingParams(**sampling_kwargs)

    records_by_question: list[list[SampleRecord]] = []
    for offset in range(0, len(subset), args.batch_size):
        chunk = subset[offset : offset + args.batch_size]
        prompt_chunk = prompts[offset : offset + args.batch_size]
        print(
            f"Generating {offset + 1}-{offset + len(chunk)} / {len(subset)} "
            f"({len(chunk)} prompts x {args.n_samples})",
            flush=True,
        )
        outputs = llm.generate(prompt_chunk, sampling_params, use_tqdm=False)
        for row, rendered_prompt, request_out in zip(chunk, prompt_chunk, outputs):
            group: list[SampleRecord] = []
            for sample_i, completion in enumerate(request_out.outputs):
                text = completion.text
                score = tooluse.compute_score(text, row.answer)
                token_ids = getattr(completion, "token_ids", None)
                group.append(
                    SampleRecord(
                        subset_i=row.subset_i,
                        row_i=row.row_i,
                        idx=row.idx,
                        sample_i=sample_i,
                        prompt=row.prompt,
                        rendered_prompt=rendered_prompt,
                        output=text,
                        gold=row.answer,
                        score=float(score["score"]),
                        acc=float(score["acc"]),
                        pred=str(score["pred"]),
                        incorrect_format=int(score["incorrect_format"]),
                        feedback=str(score["feedback"]),
                        finish_reason=getattr(completion, "finish_reason", None),
                        response_chars=len(text),
                        response_tokens=len(token_ids) if token_ids is not None else None,
                    )
                )
            records_by_question.append(group)

    metrics = summarize(records_by_question, args.n_samples)
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_path": str(data_path),
        "subset_mode": args.subset_mode,
        "seed": args.seed,
        "model": args.model,
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "n_samples": args.n_samples,
            "enable_thinking": args.enable_thinking,
        },
        "metrics": metrics,
        "output_dir": str(out_dir),
    }
    write_outputs(out_dir, records_by_question, summary)
    return records_by_question, summary, out_dir


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET_PATH)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--n-questions", type=int, default=0, help="0 means all rows.")
    ap.add_argument("--subset-mode", choices=["first", "random"], default="first")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-samples", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--tensor-parallel-size", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--enable-thinking", action="store_true")
    return ap.parse_args()


def main() -> None:
    _records, summary, out_dir = evaluate(parse_args())
    print(json.dumps(summary["metrics"], indent=2), flush=True)
    print(f"Outputs written to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
