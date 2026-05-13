#!/usr/bin/env python3
"""Merge multiple same-base LoRA seed checkpoints and evaluate endpoints/merge."""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_qwen2p5_hard_merge import (  # noqa: E402
    evaluate_adapter,
    load_adapter_config,
    load_jsonl,
    render_prompt,
    validate_adapter_dir,
)

DEFAULT_ADAPTERS = [
    "seed0=/home/mila/a/aghajohm/scratch/ttrl_runs/"
    "GRPO-chemistry-baseline-fix1-seed0-lr3e-5-temp0.7/lora_archive/global_step_85",
    "seed1=/home/mila/a/aghajohm/scratch/ttrl_runs/"
    "GRPO-chemistry-baseline-fix1-seed1-lr3e-5-temp0.7/lora_archive/global_step_125",
    "seed2=/home/mila/a/aghajohm/scratch/ttrl_runs/"
    "GRPO-chemistry-baseline-fix1-seed2-lr3e-5-temp0.7/lora_archive/global_step_65",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--dataset", default="chemistry")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--adapter",
        action="append",
        default=None,
        help="Adapter spec LABEL=PATH. Repeat for each seed.",
    )
    parser.add_argument("--weights", default=None, help="Comma-separated merge weights; default equal.")
    parser.add_argument(
        "--merge-output-dir",
        type=Path,
        default=Path("/home/mila/a/aghajohm/scratch/eval_merges/chemistry_baseline_fix1_seed_merge/merged_adapter"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/home/mila/a/aghajohm/scratch/eval_merges/chemistry_baseline_fix1_seed_merge"),
    )
    parser.add_argument("--merge-lora-alpha", type=int, default=None)
    parser.add_argument("--force-merge", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--skip-endpoints", action="store_true")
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


def parse_adapter_specs(specs):
    adapters = []
    for spec in specs or DEFAULT_ADAPTERS:
        if "=" not in spec:
            raise ValueError(f"Adapter specs must be LABEL=PATH, got {spec!r}")
        label, path = spec.split("=", 1)
        label = label.strip()
        if not label:
            raise ValueError(f"Empty adapter label in {spec!r}")
        adapters.append((label, validate_adapter_dir(Path(path))))
    if len(adapters) < 2:
        raise ValueError("Need at least two adapters to merge.")
    return adapters


def parse_weights(raw, n):
    if raw is None:
        weights = [1.0 / n] * n
    else:
        weights = [float(x.strip()) for x in raw.split(",") if x.strip()]
        if len(weights) != n:
            raise ValueError(f"Expected {n} weights, got {len(weights)}")
        total = sum(weights)
        if total == 0:
            raise ValueError("Merge weights must not sum to zero.")
        weights = [w / total for w in weights]
    return weights


def paired_key(key, src, dst):
    if not key.endswith(src):
        raise ValueError(f"Expected key ending in {src}: {key}")
    return key[: -len(src)] + dst


def merge_lora_adapters(adapters, weights, out_dir, merge_lora_alpha=None, force=False):
    out_dir = out_dir.expanduser().resolve()
    cfg_path = out_dir / "adapter_config.json"
    weights_path = out_dir / "adapter_model.safetensors"
    if cfg_path.exists() and weights_path.exists() and not force:
        return out_dir

    cfgs = [load_adapter_config(path) for _, path in adapters]
    ref_cfg = cfgs[0]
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
    for idx, cfg in enumerate(cfgs[1:], start=1):
        mismatches = [field for field in comparable_fields if ref_cfg.get(field) != cfg.get(field)]
        if mismatches:
            raise ValueError(f"Adapter {idx} config mismatches: {mismatches}")
        if sorted(ref_cfg.get("target_modules", [])) != sorted(cfg.get("target_modules", [])):
            raise ValueError(f"Adapter {idx} target_modules differ.")

    states = [load_file(str(path / "adapter_model.safetensors")) for _, path in adapters]
    keyset = set(states[0])
    for idx, state in enumerate(states[1:], start=1):
        if set(state) != keyset:
            raise ValueError(f"Adapter {idx} tensor keys differ from adapter 0.")

    ranks = [int(cfg["r"]) for cfg in cfgs]
    alphas = [float(cfg["lora_alpha"]) for cfg in cfgs]
    merged_rank = sum(ranks)
    merged_alpha = int(merge_lora_alpha) if merge_lora_alpha is not None else merged_rank
    merged_scale = merged_alpha / merged_rank
    scales = [alpha / rank for alpha, rank in zip(alphas, ranks)]

    merged_state = {}
    a_suffix = "lora_A.weight"
    b_suffix = "lora_B.weight"
    for key in sorted(keyset):
        if key.endswith(a_suffix):
            b_key = paired_key(key, a_suffix, b_suffix)
            if b_key not in keyset:
                raise ValueError(f"Missing paired B tensor for {key}")
            a_tensors = [state[key].to(torch.float32) for state in states]
            ref_tail = a_tensors[0].shape[1:]
            if any(t.shape[1:] != ref_tail for t in a_tensors):
                raise ValueError(f"LoRA A shape mismatch for {key}")
            merged_state[key] = torch.cat(a_tensors, dim=0).contiguous()
        elif key.endswith(b_suffix):
            b_tensors = [state[key].to(torch.float32) for state in states]
            ref_head = b_tensors[0].shape[:1]
            if any(t.shape[:1] != ref_head for t in b_tensors):
                raise ValueError(f"LoRA B shape mismatch for {key}")
            scaled = [
                tensor * (weight * scale / merged_scale)
                for tensor, weight, scale in zip(b_tensors, weights, scales)
            ]
            merged_state[key] = torch.cat(scaled, dim=1).contiguous()
        else:
            raise ValueError(f"Unexpected adapter tensor key: {key}")

    merged_cfg = dict(ref_cfg)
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
        "adapters": [{"label": label, "path": str(path), "weight": weight} for (label, path), weight in zip(adapters, weights)],
        "ranks": ranks,
        "alphas": alphas,
        "merged_rank": merged_rank,
        "merged_lora_alpha": merged_alpha,
        "formula": "Delta_merge = sum_i w_i * Delta_i",
    }
    with (out_dir / "merge_metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)
    return out_dir


def vllm_lora_rank_bucket(rank):
    for allowed in [1, 8, 16, 32, 64, 128, 256, 320, 512]:
        if rank <= allowed:
            return allowed
    raise ValueError(f"LoRA rank {rank} is too large for vLLM's configured buckets.")


def main():
    args = parse_args()
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    adapters = parse_adapter_specs(args.adapter)
    weights = parse_weights(args.weights, len(adapters))
    merged_adapter = merge_lora_adapters(
        adapters,
        weights,
        args.merge_output_dir,
        merge_lora_alpha=args.merge_lora_alpha,
        force=args.force_merge,
    )
    print(f"Merged adapter: {merged_adapter}", flush=True)
    if args.merge_only:
        return

    dataset_dir = args.data_root.expanduser().resolve() / "ourdatasets" / "sciknoweval" / args.dataset
    test_path = dataset_dir / "test.json"
    rows = load_jsonl(test_path)[: args.n_test]
    print(f"Loaded {len(rows)} test rows from {test_path}", flush=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    prompts = [render_prompt(tokenizer, row["prompt"]) for row in rows]
    max_lora_rank = vllm_lora_rank_bucket(
        max([int(load_adapter_config(path)["r"]) for _, path in adapters] + [int(load_adapter_config(merged_adapter)["r"])])
    )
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

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "base_model": args.base_model,
        "dataset": args.dataset,
        "test_path": str(test_path),
        "n_test": len(rows),
        "n_samples": args.n_samples,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "adapters": [{"label": label, "path": str(path), "weight": weight} for (label, path), weight in zip(adapters, weights)],
        "merged_adapter": str(merged_adapter),
    }
    with (output_dir / "manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)

    eval_specs = []
    adapter_id = 1
    if not args.skip_endpoints:
        for label, path in adapters:
            eval_specs.append((label, adapter_id, path))
            adapter_id += 1
    eval_specs.append(("merged_equal", adapter_id, merged_adapter))

    summaries = []
    for label, lora_id, adapter_dir in eval_specs:
        print(f"\nEvaluating {label}: {adapter_dir}", flush=True)
        summaries.append(evaluate_adapter(label, lora_id, adapter_dir, llm, prompts, rows, sampling_params, output_dir))

    with (output_dir / "summary.json").open("w") as f:
        json.dump({"runs": summaries, "manifest": manifest}, f, indent=2)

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
