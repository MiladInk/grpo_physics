#!/usr/bin/env python3
"""Merge Qwen2.5 full-uniform and hard-only LoRA checkpoints, then evaluate.

The merge is done in LoRA-delta space. For two adapters with deltas

    delta_i = B_i @ A_i * (lora_alpha_i / r_i)

this script writes a rank-(r1+r2) adapter whose delta is the weighted average
of both deltas. That avoids the invalid shortcut of averaging LoRA A/B factors
directly.
"""

import argparse
import json
import os
import re
import statistics
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FULL_ADAPTER = Path(
    "/home/mila/a/aghajohm/scratch/ttrl_runs/"
    "GRPO-chemistry_uniform-qwen2p5_7b_ckpt-seed0-lr3e-5-temp0.7/"
    "lora_archive/global_step_740"
)
DEFAULT_HARD_ADAPTER = Path(
    "/home/mila/a/aghajohm/scratch/ttrl_runs/"
    "GRPO-chemistry_uniform_hard__val_chemistry_uniform-hardq25-seed0-lr3e-5-temp0.7/"
    "lora_archive/global_step_140"
)
DEFAULT_MERGE_DIR = Path(
    "/home/mila/a/aghajohm/scratch/eval_merges/"
    "qwen2p5_uniform_step740_hard_step140_equal_lora/merged_adapter"
)
DEFAULT_OUTPUT_DIR = Path(
    "/home/mila/a/aghajohm/scratch/eval_merges/"
    "qwen2p5_uniform_step740_hard_step140_equal_lora"
)

SYSTEM_PROMPT = (
    "\nGiven a question and four options, please select the right answer. "
    "Respond in the following format:\n<reasoning>\n...\n</reasoning>\n<answer>\n...\n</answer>\n\n"
    "For the answer, only output the letter corresponding to the correct option (A, B, C, or D), "
    "and nothing else. Do not restate the answer text. For example, if the answer is \"A\", just output:\n"
    "<answer>\nA\n</answer>\n"
)

PRED_LABELS = ["A", "B", "C", "D", "IDK", None]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dataset", default="chemistry-uniform")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--full-adapter", type=Path, default=DEFAULT_FULL_ADAPTER)
    parser.add_argument("--hard-adapter", type=Path, default=DEFAULT_HARD_ADAPTER)
    parser.add_argument("--merge-output-dir", type=Path, default=DEFAULT_MERGE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--full-weight", type=float, default=0.5)
    parser.add_argument("--hard-weight", type=float, default=0.5)
    parser.add_argument(
        "--hard-weight-grid",
        default=None,
        help=(
            "Comma-separated hard weights to sweep, e.g. 0.1,0.25,0.5,0.75. "
            "Each merged adapter uses full_weight=1-hard_weight."
        ),
    )
    parser.add_argument(
        "--skip-endpoints",
        action="store_true",
        help="Only evaluate merged adapters, not the original full/hard adapters.",
    )
    parser.add_argument("--merge-lora-alpha", type=int, default=None)
    parser.add_argument("--force-merge", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--n-test", type=int, default=210)
    parser.add_argument("--n-samples", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-model-len", type=int, default=10240)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def parse_hard_weight_grid(args):
    if args.hard_weight_grid is None:
        return [args.hard_weight]
    weights = []
    for raw in args.hard_weight_grid.split(","):
        raw = raw.strip()
        if not raw:
            continue
        value = float(raw)
        if value < 0 or value > 1:
            raise ValueError(f"Hard weights must be in [0, 1], got {value}")
        weights.append(value)
    if not weights:
        raise ValueError("--hard-weight-grid did not contain any weights")
    return weights


def weight_label(hard_weight):
    value = round(float(hard_weight), 6)
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text.replace(".", "p")


def load_jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


def load_adapter_config(adapter_dir):
    path = adapter_dir / "adapter_config.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing adapter config: {path}")
    with path.open() as f:
        return json.load(f)


def validate_adapter_dir(adapter_dir):
    adapter_dir = adapter_dir.expanduser().resolve()
    if not (adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter_dir}")
    if not (adapter_dir / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"Missing adapter_model.safetensors in {adapter_dir}")
    return adapter_dir


def _paired_key(key, src, dst):
    if not key.endswith(src):
        raise ValueError(f"Expected key ending in {src}: {key}")
    return key[: -len(src)] + dst


def merge_lora_adapters(full_dir, hard_dir, out_dir, full_weight, hard_weight, merge_lora_alpha=None, force=False):
    full_dir = validate_adapter_dir(full_dir)
    hard_dir = validate_adapter_dir(hard_dir)
    out_dir = out_dir.expanduser().resolve()
    cfg_path = out_dir / "adapter_config.json"
    weights_path = out_dir / "adapter_model.safetensors"

    if cfg_path.exists() and weights_path.exists() and not force:
        return out_dir

    full_cfg = load_adapter_config(full_dir)
    hard_cfg = load_adapter_config(hard_dir)

    comparable_fields = [
        "base_model_name_or_path",
        "peft_type",
        "task_type",
        "bias",
        "fan_in_fan_out",
        "use_rslora",
        "use_dora",
        "rank_pattern",
        "alpha_pattern",
    ]
    mismatches = [
        field
        for field in comparable_fields
        if full_cfg.get(field) != hard_cfg.get(field)
    ]
    if mismatches:
        raise ValueError(f"Adapter configs are incompatible for fields: {mismatches}")
    if sorted(full_cfg.get("target_modules", [])) != sorted(hard_cfg.get("target_modules", [])):
        raise ValueError("Adapter target_modules differ.")

    total_weight = full_weight + hard_weight
    if total_weight == 0:
        raise ValueError("Merge weights must not sum to zero.")
    full_weight = full_weight / total_weight
    hard_weight = hard_weight / total_weight

    full_rank = int(full_cfg["r"])
    hard_rank = int(hard_cfg["r"])
    merged_rank = full_rank + hard_rank
    merged_alpha = int(merge_lora_alpha) if merge_lora_alpha is not None else merged_rank
    merged_scale = merged_alpha / merged_rank
    full_scale = float(full_cfg["lora_alpha"]) / full_rank
    hard_scale = float(hard_cfg["lora_alpha"]) / hard_rank

    full_state = load_file(str(full_dir / "adapter_model.safetensors"))
    hard_state = load_file(str(hard_dir / "adapter_model.safetensors"))
    if set(full_state) != set(hard_state):
        only_full = sorted(set(full_state) - set(hard_state))[:5]
        only_hard = sorted(set(hard_state) - set(full_state))[:5]
        raise ValueError(f"Adapter tensor keys differ. only_full={only_full}, only_hard={only_hard}")

    merged_state = {}
    a_suffix = "lora_A.weight"
    b_suffix = "lora_B.weight"
    for key in sorted(full_state):
        if key.endswith(a_suffix):
            b_key = _paired_key(key, a_suffix, b_suffix)
            if b_key not in full_state:
                raise ValueError(f"Missing paired B tensor for {key}")
            full_a = full_state[key].to(torch.float32)
            hard_a = hard_state[key].to(torch.float32)
            if full_a.shape[1:] != hard_a.shape[1:]:
                raise ValueError(f"LoRA A shape mismatch for {key}: {full_a.shape} vs {hard_a.shape}")
            merged_state[key] = torch.cat([full_a, hard_a], dim=0).contiguous()
        elif key.endswith(b_suffix):
            full_b = full_state[key].to(torch.float32)
            hard_b = hard_state[key].to(torch.float32)
            if full_b.shape[:1] != hard_b.shape[:1]:
                raise ValueError(f"LoRA B shape mismatch for {key}: {full_b.shape} vs {hard_b.shape}")
            full_factor = full_weight * full_scale / merged_scale
            hard_factor = hard_weight * hard_scale / merged_scale
            merged_state[key] = torch.cat(
                [full_b * full_factor, hard_b * hard_factor],
                dim=1,
            ).contiguous()
        else:
            raise ValueError(f"Unexpected adapter tensor key: {key}")

    merged_cfg = dict(full_cfg)
    merged_cfg["r"] = merged_rank
    merged_cfg["lora_alpha"] = merged_alpha
    merged_cfg["inference_mode"] = True
    merged_cfg["target_modules"] = sorted(merged_cfg["target_modules"])

    out_dir.mkdir(parents=True, exist_ok=True)
    with cfg_path.open("w") as f:
        json.dump(merged_cfg, f, indent=4)
    save_file(merged_state, str(weights_path))

    metadata = {
        "method": "exact_weighted_average_in_lora_delta_space",
        "full_adapter": str(full_dir),
        "hard_adapter": str(hard_dir),
        "normalized_full_weight": full_weight,
        "normalized_hard_weight": hard_weight,
        "full_rank": full_rank,
        "hard_rank": hard_rank,
        "merged_rank": merged_rank,
        "full_lora_alpha": full_cfg["lora_alpha"],
        "hard_lora_alpha": hard_cfg["lora_alpha"],
        "merged_lora_alpha": merged_alpha,
        "formula": "Delta_merge = w_full * Delta_full + w_hard * Delta_hard",
    }
    with (out_dir / "merge_metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)
    return out_dir


def build_merge_specs(args, full_adapter, hard_adapter):
    hard_weights = parse_hard_weight_grid(args)
    specs = []
    for hard_weight in hard_weights:
        full_weight = 1.0 - hard_weight if args.hard_weight_grid is not None else args.full_weight
        if len(hard_weights) == 1 and args.hard_weight_grid is None:
            merge_dir = args.merge_output_dir
            label = "merged_equal" if abs(hard_weight - 0.5) < 1e-9 and abs(full_weight - 0.5) < 1e-9 else (
                f"merged_hardw{weight_label(hard_weight)}"
            )
        else:
            label = f"merged_hardw{weight_label(hard_weight)}"
            merge_dir = args.output_dir / "merged_adapters" / label
        adapter_dir = merge_lora_adapters(
            full_adapter,
            hard_adapter,
            merge_dir,
            full_weight,
            hard_weight,
            merge_lora_alpha=args.merge_lora_alpha,
            force=args.force_merge,
        )
        specs.append(
            {
                "label": label,
                "adapter_dir": adapter_dir,
                "full_weight": full_weight,
                "hard_weight": hard_weight,
            }
        )
    return specs


def render_prompt(tokenizer, query):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def extract_answer_letter(text):
    match = re.search(r"<answer>\s*(IDK|[ABCD])\s*</answer>", text)
    if match:
        return match.group(1)
    fallback = re.search(r"\b(IDK|[ABCD])\b", text)
    return fallback.group(1) if fallback else None


def percentile(values, q):
    if not values:
        return 0
    idx = round((len(values) - 1) * q)
    return sorted(values)[idx]


def label_counter(counter):
    return {str(label): int(counter.get(label, 0)) for label in PRED_LABELS}


def evaluate_adapter(label, adapter_id, adapter_dir, llm, prompts, rows, sampling_params, out_dir):
    from vllm.lora.request import LoRARequest

    golds = [row["answer"] for row in rows]
    lora_request = LoRARequest(label, adapter_id, str(adapter_dir))
    outputs = llm.generate(prompts, sampling_params, lora_request=lora_request)

    texts_by_q = [[completion.text for completion in request_output.outputs] for request_output in outputs]
    preds_by_q = [[extract_answer_letter(text) for text in texts] for texts in texts_by_q]
    flat_preds = [pred for preds in preds_by_q for pred in preds]
    flat_correct = [
        pred == gold
        for preds, gold in zip(preds_by_q, golds)
        for pred in preds
    ]
    any_correct = [any(pred == gold for pred in preds) for preds, gold in zip(preds_by_q, golds)]
    first_correct = [preds[0] == gold if preds else False for preds, gold in zip(preds_by_q, golds)]
    majority_preds = [
        Counter(preds).most_common(1)[0][0] if preds else None
        for preds in preds_by_q
    ]
    majority_correct = [pred == gold for pred, gold in zip(majority_preds, golds)]
    lengths = [len(text) for texts in texts_by_q for text in texts]
    choice_counts = Counter(flat_preds)

    summary = {
        "label": label,
        "adapter_dir": str(adapter_dir),
        "n_questions": len(rows),
        "n_samples": len(flat_preds),
        "samples_per_question": len(texts_by_q[0]) if texts_by_q else 0,
        "sample_accuracy": sum(flat_correct) / max(len(flat_correct), 1),
        "first_sample_accuracy": sum(first_correct) / max(len(first_correct), 1),
        "majority_accuracy": sum(majority_correct) / max(len(majority_correct), 1),
        "pass_at_k": sum(any_correct) / max(len(any_correct), 1),
        "invalid_fraction": sum(pred is None for pred in flat_preds) / max(len(flat_preds), 1),
        "choice_counts": label_counter(choice_counts),
        "choice_fraction": {
            key: value / max(len(flat_preds), 1)
            for key, value in label_counter(choice_counts).items()
        },
        "output_length_chars": {
            "mean": statistics.fmean(lengths) if lengths else 0,
            "median": statistics.median(lengths) if lengths else 0,
            "p75": percentile(lengths, 0.75),
            "p95": percentile(lengths, 0.95),
            "max": max(lengths) if lengths else 0,
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{label}_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    with (out_dir / f"{label}_outputs.jsonl").open("w") as f:
        for q_idx, (row, prompt, texts, preds, majority_pred) in enumerate(
            zip(rows, prompts, texts_by_q, preds_by_q, majority_preds)
        ):
            for sample_idx, (text, pred) in enumerate(zip(texts, preds)):
                f.write(
                    json.dumps(
                        {
                            "q_idx": q_idx,
                            "sample_idx": sample_idx,
                            "input": prompt,
                            "output": text,
                            "gts": row["answer"],
                            "pred": pred,
                            "acc": int(pred == row["answer"]),
                            "majority_pred": majority_pred,
                        }
                    )
                    + "\n"
                )
    return summary


def main():
    args = parse_args()
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    full_adapter = validate_adapter_dir(args.full_adapter)
    hard_adapter = validate_adapter_dir(args.hard_adapter)
    merge_specs = build_merge_specs(args, full_adapter, hard_adapter)
    for spec in merge_specs:
        print(
            f"Merged adapter {spec['label']}: {spec['adapter_dir']} "
            f"(full={spec['full_weight']:.3f}, hard={spec['hard_weight']:.3f})",
            flush=True,
        )
    if args.merge_only:
        return

    dataset_dir = args.data_root.expanduser().resolve() / "ourdatasets" / "sciknoweval" / args.dataset
    test_path = dataset_dir / "test.json"
    if not test_path.exists():
        raise FileNotFoundError(f"Missing test split: {test_path}")
    rows = load_jsonl(test_path)[: args.n_test]
    print(f"Loaded {len(rows)} test rows from {test_path}", flush=True)

    n_adapters = len(merge_specs) + (0 if args.skip_endpoints else 2)
    print(f"Loading vLLM once and hot-swapping {n_adapters} LoRA adapters...", flush=True)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    prompts = [render_prompt(tokenizer, row["prompt"]) for row in rows]
    adapter_ranks = [
        int(load_adapter_config(full_adapter)["r"]),
        int(load_adapter_config(hard_adapter)["r"]),
        *[int(load_adapter_config(spec["adapter_dir"])["r"]) for spec in merge_specs],
    ]
    max_lora_rank = max(adapter_ranks)
    llm = LLM(
        model=args.base_model,
        tokenizer=args.base_model,
        trust_remote_code=True,
        enable_lora=True,
        max_lora_rank=max_lora_rank,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
    )
    sampling_params = SamplingParams(
        n=args.n_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    run_manifest = {
        "base_model": args.base_model,
        "dataset": args.dataset,
        "test_path": str(test_path),
        "n_test": len(rows),
        "n_samples": args.n_samples,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "max_model_len": args.max_model_len,
        "full_adapter": str(full_adapter),
        "hard_adapter": str(hard_adapter),
        "merged_adapters": [
            {
                "label": spec["label"],
                "adapter_dir": str(spec["adapter_dir"]),
                "full_weight": spec["full_weight"],
                "hard_weight": spec["hard_weight"],
            }
            for spec in merge_specs
        ],
        "full_weight": args.full_weight,
        "hard_weight": args.hard_weight,
        "hard_weight_grid": parse_hard_weight_grid(args),
        "normalized_merge_formula": "Delta_merge = w_full * Delta_full + w_hard * Delta_hard",
    }
    args.output_dir.expanduser().resolve().mkdir(parents=True, exist_ok=True)
    with (args.output_dir.expanduser().resolve() / "manifest.json").open("w") as f:
        json.dump(run_manifest, f, indent=2)

    eval_specs = []
    next_adapter_id = 1
    if not args.skip_endpoints:
        eval_specs.extend([
            ("full_uniform", next_adapter_id, full_adapter),
            ("hard_only", next_adapter_id + 1, hard_adapter),
        ])
        next_adapter_id += 2
    for spec in merge_specs:
        eval_specs.append((spec["label"], next_adapter_id, spec["adapter_dir"]))
        next_adapter_id += 1
    summaries = []
    for label, adapter_id, adapter_dir in eval_specs:
        print(f"\nEvaluating {label}: {adapter_dir}", flush=True)
        summaries.append(
            evaluate_adapter(
                label,
                adapter_id,
                adapter_dir,
                llm,
                prompts,
                rows,
                sampling_params,
                args.output_dir.expanduser().resolve(),
            )
        )

    with (args.output_dir.expanduser().resolve() / "summary.json").open("w") as f:
        json.dump({"runs": summaries, "manifest": run_manifest}, f, indent=2)

    print("\nSummary", flush=True)
    print("label          sample_acc  majority  pass@k  invalid  A/B/C/D/IDK/None", flush=True)
    for summary in summaries:
        counts = summary["choice_counts"]
        count_str = "/".join(str(counts[k]) for k in ["A", "B", "C", "D", "IDK", "None"])
        print(
            f"{summary['label']:<14}"
            f"{summary['sample_accuracy']:.3f}       "
            f"{summary['majority_accuracy']:.3f}     "
            f"{summary['pass_at_k']:.3f}   "
            f"{summary['invalid_fraction']:.3f}    "
            f"{count_str}",
            flush=True,
        )


if __name__ == "__main__":
    main()
