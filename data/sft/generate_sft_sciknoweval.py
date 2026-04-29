"""Generate an SFT dataset from a sciknoweval split by sampling from an LLM.

Pipeline:
    1. Load the sciknoweval JSONL split (one row per question, fields: prompt,
       system, answer, choices_raw, ...).
    2. Run vLLM offline batched generation: N responses per question via the
       tokenizer chat template (system + user turns, add_generation_prompt=True)
       — identical formatting to what verl's GRPO eval path uses at inference.
    3. Parse <answer>X</answer> with the same extractor as the RL reward fn
       (verl.utils.reward_score.feedback.mcq) and mark a response correct when
       (a) the format regex matches AND (b) the extracted letter equals the
       ground-truth answer.
    4. Print correctness statistics.
    5. For every question with >=1 cleanly-parsed correct response, keep a
       single random one and emit a row with a `messages` column of shape
       [{system}, {user}, {assistant}] — the format consumed by verl's
       MultiTurnSFTDataset (verl/utils/dataset/multiturn_sft_dataset.py).

Output layout (inside --out):
    train.parquet   — SFT data, one row per kept question
    meta.json       — generation config + per-question stats
    samples.jsonl   — first ~20 kept rows for human inspection
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from verl.utils.reward_score.feedback.mcq import extract_xml_answer, is_correct_format
except ModuleNotFoundError:
    def extract_xml_answer(text: str) -> str:
        answer = text.split("<answer>")[-1]
        answer = answer.split("</answer>")[0]
        return answer.strip()

    def is_correct_format(text: str) -> bool:
        return re.search(r"<answer>\s*(A|B|C|D)\s*</answer>$", text) is not None


LABELS = ("A", "B", "C", "D")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_chat_messages(row: dict) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": row["system"]},
        {"role": "user", "content": row["prompt"]},
    ]


def classify_response(text: str, gt: str) -> tuple[bool, bool, str]:
    """Return (answer_correct, correct_format, extracted_letter).

    The GRPO reward path scores accuracy from the extracted answer letter even
    if the strict XML-format regex fails. For SFT rows we still keep only
    strict-format correct responses, but report both metrics so dataset yield
    is not mistaken for base-model MCQ accuracy.
    """
    pred = extract_xml_answer(text)
    correct_format = is_correct_format(text)
    return pred == gt, correct_format, pred


def compact_pred(pred: str) -> str | None:
    pred = pred.strip()
    return pred if pred in LABELS else None


def resolve_model_assets(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve vLLM model/tokenizer/LoRA settings.

    GRPO checkpoints are saved as base model + PEFT adapter under:
      global_step_N/actor/{huggingface,lora_adapter}

    Passing that checkpoint directory to vLLM as --model will not load the
    trained adapter. Use --checkpoint or --adapter so the request carries the
    LoRA adapter explicitly.
    """
    if args.checkpoint is not None and args.adapter is not None:
        raise SystemExit("Use only one of --checkpoint or --adapter.")

    tokenizer_path = args.model
    adapter_path = None
    model_for_vllm = args.model
    display_model = args.model

    if args.checkpoint is not None:
        ckpt = args.checkpoint.expanduser().resolve()
        grpo_actor = ckpt / "actor"
        if (grpo_actor / "lora_adapter").exists() and (grpo_actor / "huggingface").exists():
            tokenizer_path = str(grpo_actor / "huggingface")
            adapter_path = str(grpo_actor / "lora_adapter")
            model_for_vllm = args.base_model
            display_model = f"{args.base_model} + {adapter_path}"
        elif (ckpt / "lora_adapter").exists():
            tokenizer_path = str(ckpt / "huggingface") if (ckpt / "huggingface").exists() else args.base_model
            adapter_path = str(ckpt / "lora_adapter")
            model_for_vllm = args.base_model
            display_model = f"{args.base_model} + {adapter_path}"
        elif (ckpt / "adapter_config.json").exists():
            tokenizer_path = args.base_model
            adapter_path = str(ckpt)
            model_for_vllm = args.base_model
            display_model = f"{args.base_model} + {adapter_path}"
        else:
            model_for_vllm = str(ckpt)
            tokenizer_path = str(ckpt)
            display_model = str(ckpt)

    if args.adapter is not None:
        adapter_path = str(args.adapter.expanduser().resolve())
        model_for_vllm = args.base_model
        tokenizer_path = args.tokenizer or args.base_model
        display_model = f"{args.base_model} + {adapter_path}"

    return {
        "model_for_vllm": model_for_vllm,
        "tokenizer_path": tokenizer_path,
        "adapter_path": adapter_path,
        "display_model": display_model,
    }


def summarize(
    per_q_strict_correct_counts: list[int],
    per_q_answer_correct_counts: list[int],
    per_q_format_counts: list[int],
    pred_counts: Counter,
    N: int,
) -> dict:
    def _at_least(counts: list[int]) -> dict[int, int]:
        thresholds = [0, 1, 2, 3, 5, N]
        return {
            k: sum(1 for c in counts if c >= k)
            for k in sorted(set(thresholds))
            if k <= N
        }

    total = len(per_q_strict_correct_counts)
    zero = sum(1 for c in per_q_strict_correct_counts if c == 0)
    hist = Counter(per_q_strict_correct_counts)
    answer_hist = Counter(per_q_answer_correct_counts)
    format_hist = Counter(per_q_format_counts)
    total_samples = total * N
    return {
        "num_questions": total,
        "N_per_question": N,
        "mean_accuracy": sum(per_q_strict_correct_counts) / total_samples if total_samples else 0.0,
        "strict_format_accuracy": sum(per_q_strict_correct_counts) / total_samples if total_samples else 0.0,
        "answer_accuracy_no_format_gate": sum(per_q_answer_correct_counts) / total_samples if total_samples else 0.0,
        "format_match_rate": sum(per_q_format_counts) / total_samples if total_samples else 0.0,
        "num_with_zero_correct": zero,
        "at_least_k_correct": _at_least(per_q_strict_correct_counts),
        "at_least_k_answer_correct_no_format_gate": _at_least(per_q_answer_correct_counts),
        "histogram_num_correct": dict(sorted(hist.items())),
        "histogram_num_answer_correct_no_format_gate": dict(sorted(answer_hist.items())),
        "histogram_num_format_match": dict(sorted(format_hist.items())),
        "pred_letter_counts": dict(sorted(pred_counts.items(), key=lambda kv: str(kv[0]))),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, type=Path,
                   help="Path to sciknoweval JSONL file (e.g. ourdatasets/sciknoweval/biology/train.json)")
    p.add_argument("--model", default="Qwen/Qwen3-8B",
                   help="HF model dir/id to sample directly. For LoRA checkpoints, prefer --checkpoint or --adapter.")
    p.add_argument("--base-model", default="Qwen/Qwen3-8B",
                   help="Base HF model used when --checkpoint/--adapter points to a LoRA adapter.")
    p.add_argument("--checkpoint", type=Path,
                   help="Optional checkpoint dir. GRPO layout global_step_N/actor/lora_adapter is loaded as LoRA.")
    p.add_argument("--adapter", type=Path,
                   help="Optional PEFT adapter dir to load on top of --base-model.")
    p.add_argument("--tokenizer",
                   help="Optional tokenizer path when using --adapter.")
    p.add_argument("-n", "--num-samples", type=int, default=8, dest="N")
    p.add_argument("--out", required=True, type=Path,
                   help="Output directory (user-chosen, e.g. ourdatasets/sciknoweval_sft/biology-qwen3-8b-n8)")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--generation-batch-size", type=int, default=64,
                   help="Number of questions per vLLM generate() call. Chunking enables live accuracy progress.")
    p.add_argument("--limit", type=int, default=-1,
                   help="If >0, only process this many questions (for smoke tests).")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--enable-thinking", action="store_true",
                   help="Enable Qwen3 thinking in the chat template. Default is disabled to match GRPO training/eval config.")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(args.dataset)
    if args.limit > 0:
        rows = rows[: args.limit]
    print(f"[gen-sft] loaded {len(rows)} questions from {args.dataset}")
    gold_counts = Counter(row.get("answer") for row in rows)
    print(f"[gen-sft] gold answer counts: {dict(sorted(gold_counts.items()))}")

    # vLLM imports are deferred so the module is importable in CPU-only test envs.
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    assets = resolve_model_assets(args)
    print(f"[gen-sft] model: {assets['display_model']}")
    print(f"[gen-sft] tokenizer: {assets['tokenizer_path']}")
    if assets["adapter_path"] is not None:
        print(f"[gen-sft] adapter: {assets['adapter_path']}")

    tokenizer = AutoTokenizer.from_pretrained(assets["tokenizer_path"], trust_remote_code=True)

    prompts_text: list[str] = []
    for row in rows:
        messages = build_chat_messages(row)
        prompt_str = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=args.enable_thinking,
        )
        prompts_text.append(prompt_str)

    llm_kwargs = {
        "model": assets["model_for_vllm"],
        "tokenizer": assets["tokenizer_path"],
        "tensor_parallel_size": args.tensor_parallel_size,
        "dtype": args.dtype,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "seed": args.seed,
        "trust_remote_code": True,
    }
    if assets["adapter_path"] is not None:
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = 32
    llm = LLM(**llm_kwargs)
    sampling_params = SamplingParams(
        n=args.N,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    lora_request = None
    if assets["adapter_path"] is not None:
        from vllm.lora.request import LoRARequest
        lora_request = LoRARequest("sft_source", 1, assets["adapter_path"])

    rng = random.Random(args.seed)
    per_q_strict_correct_counts: list[int] = []
    per_q_answer_correct_counts: list[int] = []
    per_q_format_counts: list[int] = []
    pred_counts: Counter = Counter()
    kept_rows: list[dict[str, Any]] = []
    per_q_records: list[dict[str, Any]] = []

    try:
        from tqdm import tqdm
    except ModuleNotFoundError:
        tqdm = None

    batch_size = args.generation_batch_size
    if batch_size <= 0:
        batch_size = len(rows) or 1

    total_rollouts = len(rows) * args.N
    finished_rollouts = 0
    answer_correct_rollouts = 0
    strict_correct_rollouts = 0
    progress = None
    if tqdm is not None:
        progress = tqdm(total=total_rollouts, desc="[gen-sft] sampling", unit="rollout")

    print(
        f"[gen-sft] generating {args.N} responses per question with "
        f"{assets['display_model']} (batch_size={batch_size})"
    )

    for start in range(0, len(rows), batch_size):
        end = min(start + batch_size, len(rows))
        batch_rows = rows[start:end]
        batch_prompts = prompts_text[start:end]
        outputs = llm.generate(batch_prompts, sampling_params, lora_request=lora_request, use_tqdm=False)

        for row, out in zip(batch_rows, outputs, strict=True):
            gt = row["answer"]
            completions = [c.text for c in out.outputs]
            correct_texts: list[str] = []
            preds: list[str] = []
            num_answer_correct = 0
            num_format = 0
            num_strict_correct = 0
            for text in completions:
                answer_correct, correct_format, pred = classify_response(text, gt)
                compact = compact_pred(pred)
                preds.append(compact or "")
                pred_counts[compact] += 1
                if answer_correct:
                    num_answer_correct += 1
                if correct_format:
                    num_format += 1
                if answer_correct and correct_format:
                    num_strict_correct += 1
                    correct_texts.append(text)
            per_q_strict_correct_counts.append(len(correct_texts))
            per_q_answer_correct_counts.append(num_answer_correct)
            per_q_format_counts.append(num_format)
            per_q_records.append({
                "idx": row.get("idx"),
                "answer": gt,
                "num_correct": len(correct_texts),
                "num_answer_correct_no_format_gate": num_answer_correct,
                "num_format_match": num_format,
                "preds": preds,
            })
            if correct_texts:
                chosen = rng.choice(correct_texts)
                kept_rows.append({
                    "messages": [
                        {"role": "system", "content": row["system"]},
                        {"role": "user", "content": row["prompt"]},
                        {"role": "assistant", "content": chosen},
                    ],
                    "idx": row.get("idx"),
                    "answer": gt,
                    "chosen_response": chosen,
                    "question": row["prompt"],
                })

            finished_rollouts += len(completions)
            answer_correct_rollouts += num_answer_correct
            strict_correct_rollouts += num_strict_correct

            answer_acc = answer_correct_rollouts / max(finished_rollouts, 1)
            strict_acc = strict_correct_rollouts / max(finished_rollouts, 1)
            if progress is not None:
                progress.update(len(completions))
                progress.set_postfix({
                    "answer": f"{answer_correct_rollouts}/{finished_rollouts} ({answer_acc:.3f})",
                    "strict": f"{strict_correct_rollouts}/{finished_rollouts} ({strict_acc:.3f})",
                })

        if progress is None:
            answer_acc = answer_correct_rollouts / max(finished_rollouts, 1)
            strict_acc = strict_correct_rollouts / max(finished_rollouts, 1)
            print(
                f"[gen-sft] finished {finished_rollouts}/{total_rollouts} rollouts | "
                f"answer={answer_correct_rollouts}/{finished_rollouts} ({answer_acc:.3f}) | "
                f"strict={strict_correct_rollouts}/{finished_rollouts} ({strict_acc:.3f})"
            )

    if progress is not None:
        progress.close()

    stats = summarize(
        per_q_strict_correct_counts,
        per_q_answer_correct_counts,
        per_q_format_counts,
        pred_counts,
        args.N,
    )
    stats["num_kept_rows"] = len(kept_rows)
    print("[gen-sft] stats:")
    print(json.dumps(stats, indent=2))

    import pandas as pd

    df = pd.DataFrame(kept_rows)
    out_parquet = args.out / "train.parquet"
    df.to_parquet(out_parquet, index=False)
    print(f"[gen-sft] wrote {len(df)} SFT rows -> {out_parquet}")

    meta = {
        "dataset": str(args.dataset),
        "model": assets["display_model"],
        "model_for_vllm": assets["model_for_vllm"],
        "tokenizer": assets["tokenizer_path"],
        "adapter": assets["adapter_path"],
        "base_model": args.base_model,
        "gold_answer_counts": dict(sorted(gold_counts.items())),
        "N": args.N,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "generation_batch_size": args.generation_batch_size,
        "enable_thinking": args.enable_thinking,
        "stats": stats,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))

    with (args.out / "samples.jsonl").open("w") as f:
        for r in kept_rows[:20]:
            f.write(json.dumps(r) + "\n")
    with (args.out / "per_question.jsonl").open("w") as f:
        for r in per_q_records:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
