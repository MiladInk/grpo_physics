#!/usr/bin/env python3
"""
Evaluate checkpoints in a GRPO/SFT run directory on a SciKnowEval dataset.

By default this evaluates only the latest checkpoint. With --all_checkpoints,
for each checkpoint found under <run_dir>/global_step_*:
  - Samples N_TRAIN random questions from train.json
  - Takes up to N_TEST questions from test.json
  - Evaluates each split in two modes: original ordering and permuted ordering
  - Saves a 4-panel heatmap PNG (train-orig, train-perm, test-orig, test-perm)
  - Saves per-checkpoint accuracy JSON

vLLM is loaded ONCE for the whole run; LoRA adapters are hot-swapped per step.

Usage:
    python scripts/eval_checkpoint_permuted.py \
        --run_dir ~/scratch/ttrl_runs/GRPO-bio-base-seed0-lr3e-5-temp0.7 \
        --dataset biology \
        --data_root /path/to/repo \
        --output_dir ~/scratch/eval_permuted
"""

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verl.utils.strategy_token_weighting import apply_strategy_prompt_to_messages


class StartupTimer:
    def __init__(self):
        self.start = time.perf_counter()
        self.last = self.start

    def mark(self, message):
        now = time.perf_counter()
        print(f"{message} [{now - self.last:.1f}s, total {now - self.start:.1f}s]", flush=True)
        self.last = now


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", type=Path,
                   help="Path to a ttrl_runs/<run_name> directory; optional with --base_model_only")
    p.add_argument("--dataset", required=True,
                   help="Dataset dir under ourdatasets/sciknoweval/, e.g. chemistry or chemistry-A")
    p.add_argument("--data_root", type=Path,
                   default=Path("/home/mila/a/aghajohm/repos/generalization_slope_different_order"),
                   help="Repo root (contains ourdatasets/ folder)")
    p.add_argument("--n_train", type=int, default=200,
                   help="Number of random train questions per checkpoint")
    p.add_argument("--n_test", type=int, default=200,
                   help="Max number of test questions per checkpoint (uses all if fewer)")
    p.add_argument("--seed", type=int, default=0,
                   help="RNG seed for sampling train questions and permutations")
    p.add_argument("--n_samples", type=int, default=4,
                   help="Samples per question (passed to vLLM as n=)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--max_tokens", type=int, default=8192)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--tensor_parallel_size", type=int, default=0,
                   help="0 = auto-detect from visible GPUs")
    p.add_argument("--enable_thinking", action="store_true",
                   help="Enable Qwen3 thinking mode (<think>...</think> block)")
    p.add_argument("--prompt_mode", "--prompt-mode", choices=["reasoning_tags", "answer_only"],
                   default="reasoning_tags",
                   help="Prompt shape for original and permuted eval prompts.")
    p.add_argument("--output_dir", type=Path,
                   default=Path("/home/mila/a/aghajohm/scratch/eval_permuted"))
    p.add_argument("--base_model", type=str, default="Qwen/Qwen3-8B")
    p.add_argument("--base_model_only", action="store_true",
                   help="Evaluate the base model without loading any LoRA adapter")
    p.add_argument("--sft_lora_alpha", type=int, default=64,
                   help="LoRA alpha to write into extracted SFT adapter configs")
    p.add_argument("--all_checkpoints", action="store_true",
                   help="Evaluate every valid global_step_* checkpoint instead of only the latest one")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def load_jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


def detect_checkpoint_kind(step_dir: Path) -> Optional[str]:
    if (step_dir / "actor" / "lora_adapter").exists() and (step_dir / "actor" / "huggingface").exists():
        return "grpo"
    if (step_dir / "lora_adapter").exists() and (step_dir / "huggingface").exists():
        return "sft_lora"
    if (step_dir / "huggingface").exists() and any(step_dir.glob("model_world_size_*_rank_*.pt")):
        return "sft"
    return None


def _tensor_to_local_bf16(tensor):
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        from torch.distributed._tensor import DTensor

    if isinstance(tensor, DTensor):
        tensor = tensor._local_tensor
    return tensor.bfloat16().cpu().contiguous()


def _write_lora_adapter_from_state_dict(state_dict, adapter_dir: Path, base_model: str, sft_lora_alpha: int):
    import peft
    from safetensors.torch import save_file

    adapter_dir.mkdir(parents=True, exist_ok=True)

    lora_params = OrderedDict()
    target_modules = set()
    lora_key = None

    for name, tensor in state_dict.items():
        if "lora_" not in name:
            continue
        lora_key = name.replace(".default.weight", ".weight")
        target_modules.add(lora_key.split(".")[-3])
        lora_params[lora_key] = _tensor_to_local_bf16(tensor)

    if not lora_params:
        raise SystemExit("No LoRA tensors found in SFT checkpoint.")

    lora_rank = min(lora_params[lora_key].shape[0], lora_params[lora_key].shape[1])
    peft_config = peft.LoraConfig(
        task_type=peft.TaskType.CAUSAL_LM,
        r=lora_rank,
        lora_alpha=sft_lora_alpha,
        target_modules=sorted(target_modules),
        bias="none",
    ).to_dict()
    peft_config["task_type"] = peft_config["task_type"].value if peft_config["task_type"] else None
    peft_config["peft_type"] = peft_config["peft_type"].value if peft_config["peft_type"] else None
    peft_config["target_modules"] = list(peft_config["target_modules"])
    peft_config["base_model_name_or_path"] = base_model
    peft_config["inference_mode"] = True

    with (adapter_dir / "adapter_config.json").open("w") as f:
        json.dump(peft_config, f, indent=4)
    save_file(lora_params, str(adapter_dir / "adapter_model.safetensors"))


def extract_sft_lora_adapter(step_dir: Path, cache_root: Path, base_model: str, sft_lora_alpha: int):
    import torch
    from verl.model_merger.base_model_merger import ModelMergerConfig
    from verl.model_merger.fsdp_model_merger import FSDPModelMerger

    cache_root.mkdir(parents=True, exist_ok=True)
    adapter_dir = cache_root / "lora_adapter"
    adapter_cfg = adapter_dir / "adapter_config.json"
    adapter_weights = adapter_dir / "adapter_model.safetensors"
    if adapter_cfg.exists() and adapter_weights.exists():
        return adapter_dir

    fsdp_config_path = step_dir / "fsdp_config.json"
    with fsdp_config_path.open() as f:
        fsdp_cfg = json.load(f)
    world_size = int(fsdp_cfg["world_size"])

    if world_size == 1:
        state_dict = torch.load(
            step_dir / "model_world_size_1_rank_0.pt",
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
        _write_lora_adapter_from_state_dict(state_dict, adapter_dir, base_model, sft_lora_alpha)
        return adapter_dir

    config = ModelMergerConfig(
        operation="merge",
        backend="fsdp",
        local_dir=str(step_dir),
        target_dir=str(cache_root),
        trust_remote_code=True,
    )
    config.hf_model_config_path = str(step_dir / "huggingface")
    merger = FSDPModelMerger(config)

    try:
        world_size = merger._get_world_size()
        rank_zero_state_dict = merger._load_rank_zero_state_dict(world_size)
        mesh, mesh_dim_names = merger._extract_device_mesh_info(rank_zero_state_dict, world_size)
        total_shards, mesh_shape = merger._calculate_shard_configuration(mesh, mesh_dim_names)
        merged_state_dict = merger._load_and_merge_state_dicts(world_size, total_shards, mesh_shape, mesh_dim_names)
        _write_lora_adapter_from_state_dict(merged_state_dict, adapter_dir, base_model, sft_lora_alpha)
    finally:
        merger.cleanup()

    return adapter_dir


def get_eval_assets(step_dir: Path, kind: str, out_dir: Path, base_model: str, sft_lora_alpha: int):
    step_num = int(step_dir.name.split("_")[-1])
    if kind == "grpo":
        return {
            "step_num": step_num,
            "tokenizer_path": str(step_dir / "actor" / "huggingface"),
            "adapter_path": str(step_dir / "actor" / "lora_adapter"),
        }
    if kind == "sft":
        cache_root = out_dir / "_checkpoint_assets" / step_dir.name
        adapter_dir = extract_sft_lora_adapter(step_dir, cache_root, base_model, sft_lora_alpha)
        return {
            "step_num": step_num,
            "tokenizer_path": str(step_dir / "huggingface"),
            "adapter_path": str(adapter_dir),
        }
    if kind == "sft_lora":
        return {
            "step_num": step_num,
            "tokenizer_path": str(step_dir / "huggingface"),
            "adapter_path": str(step_dir / "lora_adapter"),
        }
    raise ValueError(f"Unknown checkpoint kind: {kind}")


SYSTEM_PROMPT = (
    "\nGiven a question and four options, please select the right answer. "
    "Respond in the following format:\n<reasoning>\n...\n</reasoning>\n<answer>\n...\n</answer>\n\n"
    "For the answer, only output the letter corresponding to the correct option (A, B, C, or D), "
    "and nothing else. Do not restate the answer text. For example, if the answer is \"A\", just output:\n"
    "<answer>\nA\n</answer>\n"
)


def render_prompt(tokenizer, query, enable_thinking=False, prompt_mode="reasoning_tags"):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]
    if prompt_mode == "answer_only":
        messages = apply_strategy_prompt_to_messages(messages, prompt_mode="answer_only")
    elif prompt_mode != "reasoning_tags":
        raise ValueError(f"Unsupported prompt mode: {prompt_mode!r}")
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def extract_answer_letter(text):
    match = re.search(r"<answer>\s*(IDK|[ABCD])\s*</answer>", text)
    if match:
        return match.group(1)
    fallback = re.search(r"\b(IDK|[ABCD])\b", text)
    return fallback.group(1) if fallback else None


# ---------------------------------------------------------------------------
# Permutation helpers
# ---------------------------------------------------------------------------

def _active_labels(choices_raw):
    return [k for k in ["A", "B", "C", "D"] if choices_raw.get(k) is not None]


def _parse_choices_from_prompt(prompt_text):
    matches = re.findall(r'^([A-D]):\s*(.+)$', prompt_text, re.MULTILINE)
    return {label: text.strip() for label, text in matches} if matches else None


def _permute_prompt(prompt_text, choices_raw, perm):
    """Replace choice lines in prompt_text using the given permutation of choice values."""
    labels = _active_labels(choices_raw)
    new_lines = [f"{labels[i]}: {choices_raw[perm[i]]}" for i in range(len(labels))]
    lines = prompt_text.splitlines()
    start = end = None
    for idx, line in enumerate(lines):
        for label in labels:
            if line.startswith(f"{label}:"):
                if start is None:
                    start = idx
                end = idx
    if start is not None:
        return "\n".join(lines[:start] + new_lines + lines[end + 1:])
    # fallback: append choices after question body
    question = prompt_text.split("\n\nA:")[0].split("\nA:")[0]
    return question + "\n\n" + "\n".join(new_lines) + "\nPlease reason step by step."


def _permuted_gt(original_gt, perm):
    """Given the original correct label and the permutation of VALUES, return the new label."""
    labels = ["A", "B", "C", "D"][: len(perm)]
    try:
        return labels[perm.index(original_gt)]
    except ValueError:
        return original_gt


def build_permuted_batch(rows, rng, tokenizer, enable_thinking=False, prompt_mode="reasoning_tags"):
    """Build (permuted_prompt_str, permuted_gold) for each row."""
    prompts, golds, perms_applied = [], [], []
    for row in rows:
        original_gt = row["answer"]
        choices_raw = row.get("choices_raw") or _parse_choices_from_prompt(row["prompt"])
        if not choices_raw:
            prompts.append(render_prompt(tokenizer, row["prompt"], enable_thinking, prompt_mode))
            golds.append(original_gt)
            perms_applied.append(None)
            continue
        labels = _active_labels(choices_raw)
        perm = labels[:]
        rng.shuffle(perm)
        new_prompt_text = _permute_prompt(row["prompt"], choices_raw, perm)
        new_gt = _permuted_gt(original_gt, perm)
        prompts.append(render_prompt(tokenizer, new_prompt_text, enable_thinking, prompt_mode))
        golds.append(new_gt)
        perms_applied.append(perm)
    return prompts, golds, perms_applied


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

PRED_LABELS = ["A", "B", "C", "D", "IDK", None]
GOLD_LABELS = ["A", "B", "C", "D"]
PRED_INDEX = {label: i for i, label in enumerate(PRED_LABELS)}
GOLD_INDEX = {label: i for i, label in enumerate(GOLD_LABELS)}


def run_inference(llm, prompts, gold_list, sampling_params, lora_request):
    """Run batch inference and return aggregate stats + per-sample raw outputs."""
    outputs = llm.generate(prompts, sampling_params, lora_request=lora_request)
    texts_by_q = [[c.text for c in out.outputs] for out in outputs]
    preds_by_q = [[extract_answer_letter(t) for t in ts] for ts in texts_by_q]
    flat_preds = [p for ps in preds_by_q for p in ps]

    sample_acc = sum(
        p == g for ps, g in zip(preds_by_q, gold_list) for p in ps
    ) / max(len(flat_preds), 1)

    majority_preds = [Counter(ps).most_common(1)[0][0] for ps in preds_by_q]
    majority_acc = sum(p == g for p, g in zip(majority_preds, gold_list)) / max(len(gold_list), 1)

    heatmap = np.zeros((len(PRED_LABELS), len(GOLD_LABELS)), dtype=int)
    for preds, gold in zip(preds_by_q, gold_list):
        for pred in preds:
            if pred in PRED_INDEX and gold in GOLD_INDEX:
                heatmap[PRED_INDEX[pred], GOLD_INDEX[gold]] += 1

    choice_dist = dict(Counter(flat_preds))
    return sample_acc, majority_acc, heatmap, choice_dist, texts_by_q, preds_by_q


def write_val_outputs_jsonl(path, prompts, texts_by_q, preds_by_q, gold_list):
    """Write a jsonl in view_val_outputs.py-compatible format: one row per
    (question, sample) with input/output/gts/pred/acc fields."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for q_idx, (prompt, texts, preds, gold) in enumerate(
            zip(prompts, texts_by_q, preds_by_q, gold_list)
        ):
            for s_idx, (text, pred) in enumerate(zip(texts, preds)):
                row = {
                    "input": prompt,
                    "output": text,
                    "gts": gold,
                    "pred": pred,
                    "acc": int(pred == gold),
                    "q_idx": q_idx,
                    "sample_idx": s_idx,
                }
                f.write(json.dumps(row) + "\n")


def plot_four_heatmaps(results, run_name, step, n_samples, out_path):
    """
    results: list of 4 dicts with keys: title, sample_acc, majority_acc, heatmap
    order: train-orig, train-perm, test-orig, test-perm
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes_flat = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]

    for ax, res in zip(axes_flat, results):
        hm = res["heatmap"]
        im = ax.imshow(hm, cmap="Blues")
        ax.set_xticks(range(len(GOLD_LABELS)), GOLD_LABELS)
        ax.set_yticks(range(len(PRED_LABELS)), [str(l) for l in PRED_LABELS])
        ax.set_xlabel("Gold")
        ax.set_ylabel("Pred")
        ax.set_title(
            f"{res['title']}\n"
            f"sample acc={res['sample_acc']:.3f}  majority={res['majority_acc']:.3f}"
        )
        for i in range(len(PRED_LABELS)):
            for j in range(len(GOLD_LABELS)):
                ax.text(j, i, hm[i, j], ha="center", va="center",
                        color="black", fontsize=8)
        fig.colorbar(im, ax=ax)

    fig.suptitle(
        f"{run_name}\nstep={step}  |  {n_samples} samples/question",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved plot → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # vLLM launches subprocesses that need a clean CUDA init path.
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    run_dir = None
    if args.run_dir is not None:
        run_dir = args.run_dir.expanduser().resolve()
        if not run_dir.exists():
            print(f"ERROR: run_dir does not exist: {run_dir}", file=sys.stderr)
            sys.exit(1)

    if not args.base_model_only and run_dir is None:
        print("ERROR: --run_dir is required unless --base_model_only is set", file=sys.stderr)
        sys.exit(1)

    run_name = f"base-{args.base_model.replace('/', '_')}" if args.base_model_only else run_dir.name

    valid_steps = []
    eval_assets = []
    if args.base_model_only:
        print(f"Run: {run_name}")
        print("Evaluating base model only (no adapter)")
        eval_assets = [{
            "step_num": 0,
            "tokenizer_path": args.base_model,
            "adapter_path": None,
        }]
    else:
        # Find valid checkpoints across GRPO and SFT layouts.
        all_steps = sorted(
            [p for p in run_dir.glob("global_step_*") if p.is_dir()],
            key=lambda p: int(p.name.split("_")[-1]),
        )
        valid_steps = [(s, detect_checkpoint_kind(s)) for s in all_steps]
        valid_steps = [(s, kind) for s, kind in valid_steps if kind is not None]
        if not valid_steps:
            print(f"ERROR: no valid checkpoints found in {run_dir}", file=sys.stderr)
            sys.exit(1)

        print(f"Run: {run_name}")
        if args.all_checkpoints:
            print(f"Evaluating {len(valid_steps)} checkpoints")
        else:
            valid_steps = [valid_steps[-1]]
            print(f"Evaluating last checkpoint: {valid_steps[0][0].name} ({valid_steps[0][1]})")

    # Load dataset
    data_root = args.data_root.expanduser().resolve()
    dataset_dir = data_root / "ourdatasets" / "sciknoweval" / args.dataset
    train_path = dataset_dir / "train.json"
    test_path  = dataset_dir / "test.json"
    if not train_path.exists() or not test_path.exists():
        print(f"ERROR: dataset not found or missing train/test json: {dataset_dir}", file=sys.stderr)
        sys.exit(1)

    all_train = load_jsonl(train_path)
    all_test  = load_jsonl(test_path)

    rng = random.Random(args.seed)
    train_rows = rng.sample(all_train, min(args.n_train, len(all_train)))
    test_rows  = all_test[: args.n_test]

    print(f"Train: {len(train_rows)} rows | Test: {len(test_rows)} rows")

    # Output dir
    out_dir = args.output_dir.expanduser().resolve() / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.base_model_only:
        eval_assets = [
            {
                "step_num": 0,
                "tokenizer_path": args.base_model,
                "adapter_path": None,
            }
        ]
    else:
        eval_assets = [
            get_eval_assets(step_dir, kind, out_dir, args.base_model, args.sft_lora_alpha)
            for step_dir, kind in valid_steps
        ]

    # Load vLLM (once for all checkpoints)
    print("\nLoading vLLM and tokenizer …", flush=True)
    startup = StartupTimer()
    startup.mark("Starting Python package imports")
    from transformers import AutoTokenizer
    startup.mark("Imported transformers.AutoTokenizer")
    from vllm import LLM, SamplingParams
    startup.mark("Imported vLLM LLM/SamplingParams")
    from vllm.lora.request import LoRARequest
    startup.mark("Imported vLLM LoRARequest")

    # Use first checkpoint's tokenizer if evaluating an adapter, otherwise use the base tokenizer.
    tok_path = eval_assets[0]["tokenizer_path"]
    print(f"Loading tokenizer from {tok_path}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
    startup.mark("Loaded tokenizer")

    use_lora = any(a["adapter_path"] is not None for a in eval_assets)

    if args.tensor_parallel_size > 0:
        tp_size = args.tensor_parallel_size
    else:
        import torch
        tp_size = max(torch.cuda.device_count(), 1)
    print(f"Using tensor_parallel_size={tp_size}")

    llm_kwargs = dict(
        model=args.base_model,
        tokenizer=tok_path,
        trust_remote_code=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=tp_size,
    )
    if use_lora:
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = 32
    print("Constructing vLLM engine", flush=True)
    llm = LLM(**llm_kwargs)
    startup.mark("Constructed vLLM engine")

    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        n=args.n_samples,
    )

    # Build prompt lists (fixed across checkpoints; permutations use same seed)
    perm_rng = random.Random(args.seed)

    train_orig_prompts = [
        render_prompt(tokenizer, row["prompt"], args.enable_thinking, args.prompt_mode)
        for row in train_rows
    ]
    train_orig_gold    = [row["answer"] for row in train_rows]

    test_orig_prompts  = [
        render_prompt(tokenizer, row["prompt"], args.enable_thinking, args.prompt_mode)
        for row in test_rows
    ]
    test_orig_gold     = [row["answer"] for row in test_rows]

    train_perm_prompts, train_perm_gold, _ = build_permuted_batch(
        train_rows,
        random.Random(args.seed + 1),
        tokenizer,
        args.enable_thinking,
        args.prompt_mode,
    )
    test_perm_prompts,  test_perm_gold,  _ = build_permuted_batch(
        test_rows,
        random.Random(args.seed + 2),
        tokenizer,
        args.enable_thinking,
        args.prompt_mode,
    )

    # Evaluate each checkpoint
    all_results = []

    step_dirs = [step for step, _ in valid_steps] if not args.base_model_only else [None]
    for step_dir, assets in zip(step_dirs, eval_assets):
        step_num = assets["step_num"]
        adapter_path = assets["adapter_path"]
        lora_request = None if adapter_path is None else LoRARequest(f"ckpt_{step_num}", step_num, adapter_path)

        print(f"\n{'='*60}")
        print(
            f"Evaluating step {step_num}  |  "
            f"{'base model only' if adapter_path is None else f'adapter: {adapter_path}'}"
        )
        print(f"{'='*60}")

        panels = []
        for label, slug, prompts, gold in [
            (f"Train  original  (n={len(train_rows)})", "train_orig", train_orig_prompts, train_orig_gold),
            (f"Train  permuted  (n={len(train_rows)})", "train_perm", train_perm_prompts, train_perm_gold),
            (f"Test   original  (n={len(test_rows)})",  "test_orig",  test_orig_prompts,  test_orig_gold),
            (f"Test   permuted  (n={len(test_rows)})",  "test_perm",  test_perm_prompts,  test_perm_gold),
        ]:
            print(f"  [{label}] running {len(prompts)} prompts × {args.n_samples} samples …")
            s_acc, m_acc, hm, dist, texts_by_q, preds_by_q = run_inference(
                llm, prompts, gold, sampling_params, lora_request
            )
            print(f"    sample_acc={s_acc:.3f}  majority={m_acc:.3f}  dist={dist}")
            jsonl_path = out_dir / f"val_outputs_{slug}" / f"{step_num}.jsonl"
            write_val_outputs_jsonl(jsonl_path, prompts, texts_by_q, preds_by_q, gold)
            print(f"    wrote per-sample jsonl → {jsonl_path}")
            panels.append({
                "title": label,
                "sample_acc": s_acc,
                "majority_acc": m_acc,
                "heatmap": hm,
                "choice_dist": dist,
            })

        # Save plot
        plot_path = out_dir / f"step_{step_num:05d}.png"
        plot_four_heatmaps(panels, run_name, step_num, args.n_samples, plot_path)

        # Save JSON summary
        summary = {
            "run": run_name,
            "step": step_num,
            "dataset": args.dataset,
            "prompt_mode": args.prompt_mode,
            "n_train": len(train_rows),
            "n_test": len(test_rows),
            "n_samples": args.n_samples,
            "panels": [
                {k: v for k, v in panel.items() if k != "heatmap"}
                for panel in panels
            ],
        }
        json_path = out_dir / f"step_{step_num:05d}.json"
        with json_path.open("w") as f:
            json.dump(summary, f, indent=2)

        all_results.append(summary)

    # Print final summary table
    print("\n\n" + "="*70)
    print(f"SUMMARY  —  {run_name}")
    print("="*70)
    header = f"{'Step':>8}  {'TrainOrig':>10}  {'TrainPerm':>10}  {'TestOrig':>10}  {'TestPerm':>10}"
    print(header)
    print("-"*len(header))
    for res in all_results:
        ps = res["panels"]
        print(
            f"{res['step']:>8}  "
            f"{ps[0]['sample_acc']:>10.3f}  "
            f"{ps[1]['sample_acc']:>10.3f}  "
            f"{ps[2]['sample_acc']:>10.3f}  "
            f"{ps[3]['sample_acc']:>10.3f}"
        )

    # Save combined summary
    combined_path = out_dir / "summary_all_steps.json"
    with combined_path.open("w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nCombined summary → {combined_path}")


if __name__ == "__main__":
    main()
