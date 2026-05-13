#!/usr/bin/env python3
"""Build a SciKnowEval hard subset from checkpoint mistakes.

The script samples one response per training question from a LoRA GRPO
checkpoint, drops questions answered correctly, and writes a new dataset under
``ourdatasets/sciknoweval``. The test split is copied from the source dataset
so existing training launchers can validate on either the hard dataset or the
original source dataset.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = Path(
    "/home/mila/a/aghajohm/scratch/ttrl_runs/"
    "GRPO-chemistry_uniform-qwen2p5_7b_ckpt-seed0-lr3e-5-temp0.7"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sample a trained SciKnowEval checkpoint on a train split and keep "
            "only examples it answers incorrectly."
        )
    )
    parser.add_argument("--source-dataset", default="chemistry-uniform")
    parser.add_argument("--output-dataset", default="chemistry-uniform-hard")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "ourdatasets" / "sciknoweval",
        help="Directory containing SciKnowEval dataset subdirectories.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_RUN_DIR,
        help="GRPO run directory, or a specific global_step_* checkpoint dir.",
    )
    parser.add_argument(
        "--checkpoint-step",
        type=int,
        default=None,
        help="Specific global step to use. Default: latest complete checkpoint.",
    )
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None, help="Debug limit.")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=0,
        help="0 means auto-detect visible GPUs.",
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Pass enable_thinking=True to tokenizer chat template.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--skip-preprocess",
        action="store_true",
        help="Write JSON only; do not rebuild train/test parquet files.",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _step_num(step_dir: Path) -> int:
    return int(step_dir.name.rsplit("_", 1)[-1])


def _is_complete_grpo_step(step_dir: Path) -> bool:
    adapter = step_dir / "actor" / "lora_adapter"
    tokenizer = step_dir / "actor" / "huggingface"
    return (
        step_dir.is_dir()
        and (adapter / "adapter_config.json").is_file()
        and (adapter / "adapter_model.safetensors").is_file()
        and tokenizer.is_dir()
    )


def resolve_checkpoint(run_dir: Path, checkpoint_step: int | None) -> Path:
    run_dir = run_dir.expanduser().resolve()
    if run_dir.name.startswith("global_step_"):
        if checkpoint_step is not None and _step_num(run_dir) != checkpoint_step:
            raise SystemExit(
                f"--checkpoint-step {checkpoint_step} does not match {run_dir.name}"
            )
        if not _is_complete_grpo_step(run_dir):
            raise SystemExit(f"Incomplete GRPO checkpoint: {run_dir}")
        return run_dir

    if not run_dir.is_dir():
        raise SystemExit(f"Run directory does not exist: {run_dir}")

    if checkpoint_step is not None:
        step_dir = run_dir / f"global_step_{checkpoint_step}"
        if not _is_complete_grpo_step(step_dir):
            raise SystemExit(f"Requested checkpoint is incomplete: {step_dir}")
        return step_dir

    candidates = [
        p for p in run_dir.glob("global_step_*") if _is_complete_grpo_step(p)
    ]
    if not candidates:
        raise SystemExit(f"No complete GRPO checkpoints found in {run_dir}")
    return sorted(candidates, key=_step_num)[-1]


def extract_xml_answer(text: str) -> str:
    answer = text.split("<answer>")[-1]
    answer = answer.split("</answer>")[0]
    return answer.strip()


def display_pred(pred: str) -> str:
    return pred if pred in {"A", "B", "C", "D", "IDK"} else "other"


def render_prompt(tokenizer: Any, row: dict[str, Any], enable_thinking: bool) -> str:
    messages = []
    system = row.get("system")
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": row["prompt"]})

    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if enable_thinking:
        kwargs["enable_thinking"] = True

    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


def chunked(items: list[Any], size: int):
    for start in range(0, len(items), size):
        yield start, items[start : start + size]


def build_hard_dataset(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    data_root = args.data_root.expanduser().resolve()
    source_dir = data_root / args.source_dataset
    output_dir = data_root / args.output_dataset
    source_train = source_dir / "train.json"
    source_test = source_dir / "test.json"
    if not source_train.is_file() or not source_test.is_file():
        raise SystemExit(f"Missing train/test JSON under {source_dir}")

    step_dir = resolve_checkpoint(args.run_dir, args.checkpoint_step)
    step_num = _step_num(step_dir)
    tokenizer_path = step_dir / "actor" / "huggingface"
    adapter_path = step_dir / "actor" / "lora_adapter"

    rows = load_jsonl(source_train)
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit(f"No source rows found in {source_train}")

    print(f"Source dataset: {source_dir}")
    print(f"Output dataset: {output_dir}")
    print(f"Rows to sample: {len(rows)}")
    print(f"Checkpoint: {step_dir}")
    print(f"Base model: {args.base_model}")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)

    import torch

    tp_size = (
        args.tensor_parallel_size
        if args.tensor_parallel_size > 0
        else max(torch.cuda.device_count(), 1)
    )
    llm = LLM(
        model=args.base_model,
        tokenizer=str(tokenizer_path),
        trust_remote_code=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=tp_size,
        enable_lora=True,
        max_lora_rank=32,
    )

    sampling_kwargs = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "n": 1,
        "seed": args.seed,
    }
    try:
        sampling_params = SamplingParams(**sampling_kwargs)
    except TypeError:
        sampling_kwargs.pop("seed", None)
        sampling_params = SamplingParams(**sampling_kwargs)

    lora_request = LoRARequest(f"hard_filter_step_{step_num}", step_num, str(adapter_path))

    kept_rows: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    correct_count = 0
    pred_counts: Counter[str] = Counter()
    gold_counts: Counter[str] = Counter()
    t0 = time.perf_counter()

    prompts = [render_prompt(tokenizer, row, args.enable_thinking) for row in rows]
    for start, prompt_batch in chunked(prompts, args.batch_size):
        row_batch = rows[start : start + len(prompt_batch)]
        outputs = llm.generate(prompt_batch, sampling_params, lora_request=lora_request)
        for offset, (row, output) in enumerate(zip(row_batch, outputs, strict=True)):
            text = output.outputs[0].text
            pred = extract_xml_answer(text)
            gold = row["answer"]
            correct = pred == gold
            correct_count += int(correct)
            pred_counts[display_pred(pred)] += 1
            gold_counts[gold] += 1
            if not correct:
                kept_rows.append(row)
            records.append(
                {
                    "row_index": start + offset,
                    "idx": row.get("idx"),
                    "gold": gold,
                    "pred": pred,
                    "pred_display": display_pred(pred),
                    "correct": correct,
                    "prompt": row["prompt"],
                    "output": text,
                }
            )
        print(
            f"Sampled {start + len(prompt_batch)}/{len(rows)} "
            f"({time.perf_counter() - t0:.1f}s elapsed)",
            flush=True,
        )

    del llm
    gc.collect()
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass

    kept_count = len(kept_rows)
    if kept_count == 0:
        raise SystemExit("The checkpoint answered every sampled row correctly; no hard set.")

    tmp_dir = output_dir.with_name(
        f"{output_dir.name}.tmp-{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    )
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    write_jsonl(tmp_dir / "train.json", kept_rows)
    shutil.copy2(source_test, tmp_dir / "test.json")
    write_jsonl(tmp_dir / "filter_records.jsonl", records)

    summary = {
        "source_dataset": args.source_dataset,
        "output_dataset": args.output_dataset,
        "source_train_rows": len(rows),
        "kept_train_rows": kept_count,
        "dropped_correct_rows": correct_count,
        "hard_fraction": kept_count / len(rows),
        "gold_counts": dict(gold_counts),
        "pred_counts": dict(pred_counts),
        "source_run_dir": str(args.run_dir.expanduser().resolve()),
        "source_checkpoint": str(step_dir),
        "source_checkpoint_step": step_num,
        "base_model": args.base_model,
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "n": 1,
        },
    }
    with (tmp_dir / "hard_filter_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    manifest = {
        "transform": "checkpoint_mistake_hard_subset",
        "summary_file": "hard_filter_summary.json",
        **summary,
    }
    with (tmp_dir / ".transform_manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)

    if not args.skip_preprocess:
        sys.path.insert(0, str(PROJECT_ROOT))
        from data.preprocess import run_proprocessing

        run_proprocessing(str(tmp_dir))
        (tmp_dir / ".choices_raw_ready").touch()

    if output_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"{output_dir} already exists; pass --overwrite")
        shutil.rmtree(output_dir)
    tmp_dir.replace(output_dir)

    print(json.dumps(summary, indent=2))
    print(f"Wrote hard dataset to {output_dir}")


def main() -> None:
    args = parse_args()
    build_hard_dataset(args)


if __name__ == "__main__":
    main()
