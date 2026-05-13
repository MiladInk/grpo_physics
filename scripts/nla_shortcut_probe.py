#!/usr/bin/env python3
"""Probe whether NLA explanations expose chemistry-A shortcut activations.

This script compares two Qwen2.5-7B-Instruct LoRA checkpoints on the same
chemistry-A test question:

1. Generate a response from each checkpoint.
2. Re-forward prompt + response with hidden states enabled.
3. Extract layer-20 residual vectors at selected positions.
4. Ask the Qwen2.5 layer-20 NLA activation verbalizer to describe each vector.

The default checkpoints are the vanilla Qwen2.5 checkpoint-collection runs:
chemistry-A and chemistry-uniform. The NLA verbalizer defaults to the released
Qwen2.5 layer-20 AV checkpoint from the NLA repo.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import random
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


ANSWER_RE = re.compile(r"<answer>\s*(IDK|[A-Z])\s*</answer>", re.DOTALL)

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_AV_CKPT = "kitft/nla-qwen2.5-7b-L20-av"
DEFAULT_AR_CKPT = "kitft/nla-qwen2.5-7b-L20-ar"
DEFAULT_NLA_REPO = "/home/mila/a/aghajohm/repos/natural_language_autoencoders"
DEFAULT_CHEM_A_RUN = (
    "~/scratch/ttrl_runs/"
    "GRPO-chemistry_A-qwen2p5_7b_ckpt-seed0-lr3e-5-temp0.7"
)
DEFAULT_CHEM_UNIFORM_RUN = (
    "~/scratch/ttrl_runs/"
    "GRPO-chemistry_uniform-qwen2p5_7b_ckpt-seed0-lr3e-5-temp0.7"
)
DEFAULT_DATASET = "ourdatasets/sciknoweval/chemistry-A/test.json"


@dataclass
class AdapterSpec:
    label: str
    adapter_path: str
    step: int | None


@dataclass
class ActivationRecord:
    name: str
    layer: int
    token_position: int
    token_text: str
    norm: float
    context: str
    explanation: str | None = None
    ar_mse: float | None = None
    ar_cos: float | None = None


def expand(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def resolve_hf_path(model_or_path: str, *, local_files_only: bool) -> Path | str:
    """Return a local path for HF repo IDs when possible.

    Using snapshot_download first avoids tokenizer code doing an online repo
    lookup when the snapshot is already present in HF_HOME.
    """
    p = Path(model_or_path).expanduser()
    if p.exists():
        return str(p.resolve())
    try:
        return snapshot_download(model_or_path, local_files_only=local_files_only)
    except Exception:
        if local_files_only:
            raise
        return model_or_path


def parse_step(path: Path) -> int | None:
    m = re.search(r"global_step_(\d+)", str(path))
    return int(m.group(1)) if m else None


def resolve_adapter(label: str, run_dir: str | None, adapter: str | None,
                    step: int | None) -> AdapterSpec:
    if adapter:
        p = expand(adapter)
        if not (p / "adapter_config.json").exists():
            raise SystemExit(f"{label}: no adapter_config.json under {p}")
        return AdapterSpec(label=label, adapter_path=str(p), step=parse_step(p))

    if not run_dir:
        raise SystemExit(f"{label}: provide either --{label}-run or --{label}-adapter")

    root = expand(run_dir)
    candidates: list[tuple[int, Path]] = []
    if step is not None:
        paths = [
            root / "lora_archive" / f"global_step_{step}",
            root / f"global_step_{step}" / "actor" / "lora_adapter",
        ]
    else:
        paths = sorted((root / "lora_archive").glob("global_step_*"))
        paths += sorted(root.glob("global_step_*/actor/lora_adapter"))

    for p in paths:
        cfg = p / "adapter_config.json"
        if cfg.exists():
            parsed = parse_step(p)
            candidates.append((parsed if parsed is not None else -1, p))

    if not candidates:
        suffix = f" at step {step}" if step is not None else ""
        raise SystemExit(f"{label}: no LoRA adapter found under {root}{suffix}")

    chosen_step, chosen = max(candidates, key=lambda x: x[0])
    return AdapterSpec(
        label=label,
        adapter_path=str(chosen.resolve()),
        step=chosen_step if chosen_step >= 0 else None,
    )


def load_question(path: str, row: int) -> dict[str, Any]:
    jsonl = expand(path)
    with jsonl.open() as f:
        for i, line in enumerate(f):
            if i == row:
                return json.loads(line)
    raise SystemExit(f"row {row} not found in {jsonl}")


def build_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": row["system"]},
        {"role": "user", "content": row["prompt"]},
    ]


def decode_ids(tokenizer: Any, ids: list[int] | torch.Tensor) -> str:
    if isinstance(ids, torch.Tensor):
        ids = ids.detach().cpu().tolist()
    return tokenizer.decode(
        ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )


def find_answer_letter_token(tokenizer: Any, response_ids: list[int],
                             response_text: str) -> tuple[str | None, int | None]:
    match = ANSWER_RE.search(response_text)
    if not match:
        return None, None
    pred = match.group(1)
    char_pos = match.start(1)

    try:
        enc = tokenizer(
            response_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        if enc["input_ids"] == response_ids:
            for i, (start, end) in enumerate(enc["offset_mapping"]):
                if start <= char_pos < end:
                    return pred, i
    except Exception:
        pass

    cursor = 0
    for i, token_id in enumerate(response_ids):
        piece = decode_ids(tokenizer, [token_id])
        next_cursor = cursor + len(piece)
        if cursor <= char_pos < next_cursor:
            return pred, i
        cursor = next_cursor

    return pred, None


def load_nla_module(nla_repo: str):
    path = expand(nla_repo) / "nla_inference.py"
    if not path.exists():
        raise SystemExit(f"could not find nla_inference.py at {path}")
    spec = importlib.util.spec_from_file_location("local_nla_inference", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"could not import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["local_nla_inference"] = module
    spec.loader.exec_module(module)
    return module


class DirectNLAVerbalizer:
    """Run the NLA AV directly through transformers instead of SGLang."""

    def __init__(self, checkpoint: str, nla_repo: str, *,
                 device: str, dtype: torch.dtype, local_files_only: bool):
        self.nla = load_nla_module(nla_repo)
        self.path = resolve_hf_path(checkpoint, local_files_only=local_files_only)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.path, trust_remote_code=True, local_files_only=local_files_only
        )
        self.cfg = self.nla.load_nla_config(self.path, self.tokenizer)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.path,
            torch_dtype=dtype,
            trust_remote_code=True,
            local_files_only=local_files_only,
        ).to(device)
        self.model.eval()
        self.device = device
        self.dtype = dtype
        self.embed_scale = self.nla.resolve_embed_scale(self.path)

    def _injected_embeds(self, activation: torch.Tensor) -> torch.Tensor:
        content = self.cfg.actor_prompt_template.format(
            injection_char=self.cfg.injection_char
        )
        input_ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=True,
        )
        matches = [
            i for i, tok in enumerate(input_ids)
            if tok == self.cfg.injection_token_id
            and i > 0
            and i + 1 < len(input_ids)
            and input_ids[i - 1] == self.cfg.injection_left_neighbor_id
            and input_ids[i + 1] == self.cfg.injection_right_neighbor_id
        ]
        if len(matches) != 1:
            raise RuntimeError(f"expected one NLA injection site, found {matches}")

        ids = torch.tensor(input_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        embeds = self.model.get_input_embeddings()(ids) * self.embed_scale
        v = activation.float().view(1, -1).to(self.device)
        v = self.nla.normalize_activation(v, self.cfg.injection_scale).to(embeds.dtype)
        embeds = embeds.clone()
        embeds[0, matches[0]] = v[0]
        return embeds

    @torch.inference_mode()
    def generate(self, activation: torch.Tensor, *, max_new_tokens: int,
                 temperature: float, top_p: float) -> str:
        embeds = self._injected_embeds(activation)
        attention_mask = torch.ones(
            embeds.shape[:2], dtype=torch.long, device=self.device
        )
        do_sample = temperature > 0
        gen_kwargs = {
            "inputs_embeds": embeds,
            "attention_mask": attention_mask,
            "do_sample": do_sample,
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs.update({"temperature": temperature, "top_p": top_p})
        out = self.model.generate(**gen_kwargs)
        text = decode_ids(self.tokenizer, out[0])
        match = self.nla.EXPLANATION_RE.search(text)
        return match.group(1).strip() if match else text.strip()


def maybe_load_critic(checkpoint: str | None, nla_repo: str, *,
                      device: str, dtype: torch.dtype, local_files_only: bool):
    if checkpoint is None:
        return None
    nla = load_nla_module(nla_repo)
    path = resolve_hf_path(checkpoint, local_files_only=local_files_only)
    return nla.NLACritic(path, device=device, dtype=dtype)


def load_target_model(base_model: str, adapter_path: str, *,
                      device: str, dtype: torch.dtype, local_files_only: bool):
    base_path = resolve_hf_path(base_model, local_files_only=local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(
        base_path, trust_remote_code=True, local_files_only=local_files_only
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_path,
        torch_dtype=dtype,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    model = PeftModel.from_pretrained(
        model, adapter_path, is_trainable=False, local_files_only=True
    )
    model.to(device)
    model.eval()
    return tokenizer, model


@torch.inference_mode()
def run_checkpoint(spec: AdapterSpec, base_model: str, row: dict[str, Any],
                   *, layer: int, positions: set[str], device: str,
                   dtype: torch.dtype, local_files_only: bool,
                   max_new_tokens: int, temperature: float,
                   top_p: float, context_window: int,
                   random_response_positions: int,
                   random_seed: int) -> dict[str, Any]:
    tokenizer, model = load_target_model(
        base_model, spec.adapter_path,
        device=device, dtype=dtype, local_files_only=local_files_only,
    )
    messages = build_messages(row)
    prompt_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(device)
    prompt_len = prompt_ids.shape[-1]
    prompt_attention = torch.ones_like(prompt_ids)
    do_sample = temperature > 0
    gen_kwargs = {
        "input_ids": prompt_ids,
        "attention_mask": prompt_attention,
        "do_sample": do_sample,
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs.update({"temperature": temperature, "top_p": top_p})
    generated = model.generate(**gen_kwargs)[0]
    response_ids = generated[prompt_len:].detach().cpu().tolist()
    response_text = decode_ids(tokenizer, response_ids)
    pred, answer_rel_pos = find_answer_letter_token(
        tokenizer, response_ids, response_text
    )

    outputs = model(
        input_ids=generated.unsqueeze(0).to(device),
        attention_mask=torch.ones_like(generated.unsqueeze(0)).to(device),
        output_hidden_states=True,
        use_cache=False,
    )
    hidden = outputs.hidden_states[layer][0].float().cpu()
    all_ids = generated.detach().cpu().tolist()

    selected: list[tuple[str, int]] = []
    if "prompt_last" in positions:
        selected.append(("prompt_last", prompt_len - 1))
    if "answer_letter" in positions and answer_rel_pos is not None:
        selected.append(("answer_letter", prompt_len + answer_rel_pos))
    if "generated_last" in positions and response_ids:
        selected.append(("generated_last", len(all_ids) - 1))
    if random_response_positions > 0:
        special_ids = set(tokenizer.all_special_ids or [])
        candidates = [
            pos for pos in range(prompt_len, len(all_ids))
            if all_ids[pos] not in special_ids
        ]
        if not candidates:
            candidates = list(range(prompt_len, len(all_ids)))
        rng = random.Random(f"{random_seed}:{spec.label}:{spec.step}")
        sampled = rng.sample(candidates, k=min(random_response_positions, len(candidates)))
        sampled.sort()
        selected.extend(
            (f"response_random_{i:02d}", pos)
            for i, pos in enumerate(sampled)
        )

    records: list[dict[str, Any]] = []
    vectors: dict[str, torch.Tensor] = {}
    for name, pos in selected:
        start = max(0, pos - context_window)
        end = min(len(all_ids), pos + context_window + 1)
        vector = hidden[pos].clone()
        vectors[name] = vector
        record = ActivationRecord(
            name=name,
            layer=layer,
            token_position=pos,
            token_text=decode_ids(tokenizer, [all_ids[pos]]),
            norm=float(vector.norm().item()),
            context=decode_ids(tokenizer, all_ids[start:end]),
        )
        records.append(asdict(record))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "label": spec.label,
        "adapter_path": spec.adapter_path,
        "step": spec.step,
        "prediction": pred,
        "response_text": response_text,
        "activations": records,
        "_vectors": vectors,
    }


def attach_explanations(results: list[dict[str, Any]], *,
                        verbalizer: DirectNLAVerbalizer | None,
                        critic: Any | None,
                        max_new_tokens: int, temperature: float, top_p: float) -> None:
    if verbalizer is None:
        for result in results:
            result.pop("_vectors", None)
        return

    for result in results:
        vectors: dict[str, torch.Tensor] = result.pop("_vectors")
        for record in result["activations"]:
            vector = vectors[record["name"]]
            explanation = verbalizer.generate(
                vector,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            record["explanation"] = explanation
            if critic is not None:
                mse, cos = critic.score(explanation, vector)
                record["ar_mse"] = mse
                record["ar_cos"] = cos


def output_path(path_arg: str | None) -> Path:
    if path_arg:
        return expand(path_arg)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return expand(f"nla_shortcut_probe_outputs/probe_{stamp}.json")


def parse_positions(raw: str) -> set[str]:
    allowed = {"prompt_last", "answer_letter", "generated_last"}
    out = {p.strip() for p in raw.split(",") if p.strip()}
    unknown = out - allowed
    if unknown:
        raise SystemExit(f"unknown positions {sorted(unknown)}; allowed={sorted(allowed)}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--chem-a-run", default=DEFAULT_CHEM_A_RUN)
    ap.add_argument("--chem-uniform-run", default=DEFAULT_CHEM_UNIFORM_RUN)
    ap.add_argument("--chem-a-adapter", default=None)
    ap.add_argument("--chem-uniform-adapter", default=None)
    ap.add_argument("--chem-a-step", type=int, default=None)
    ap.add_argument("--chem-uniform-step", type=int, default=None)
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--row", type=int, default=0)
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--positions", default="answer_letter,prompt_last,generated_last")
    ap.add_argument("--nla-repo", default=DEFAULT_NLA_REPO)
    ap.add_argument("--av-checkpoint", default=DEFAULT_AV_CKPT)
    ap.add_argument("--ar-checkpoint", default=None,
                    help=f"optional AR checkpoint, e.g. {DEFAULT_AR_CKPT}")
    ap.add_argument("--skip-verbalizer", action="store_true",
                    help="capture activations and responses only")
    ap.add_argument("--local-files-only", action="store_true",
                    help="do not download HF checkpoints")
    ap.add_argument("--allow-cpu", action="store_true",
                    help="allow full model execution on CPU; normally refused")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate paths, prompt construction, and CUDA only")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--nla-max-new-tokens", type=int, default=200)
    ap.add_argument("--nla-temperature", type=float, default=0.7)
    ap.add_argument("--nla-top-p", type=float, default=1.0)
    ap.add_argument("--context-window", type=int, default=6)
    ap.add_argument("--random-response-positions", type=int, default=0,
                    help="sample this many generated-response token positions per checkpoint")
    ap.add_argument("--random-seed", type=int, default=0)
    ap.add_argument("--dtype", choices=["bfloat16", "float16", "float32"],
                    default="bfloat16")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda" and not (args.allow_cpu or args.dry_run):
        raise SystemExit(
            "CUDA is not visible. Refusing to load 7B models on CPU. "
            "Use --dry-run for path validation or --allow-cpu if intentional."
        )

    specs = [
        resolve_adapter(
            "chemistry-A", args.chem_a_run, args.chem_a_adapter, args.chem_a_step
        ),
        resolve_adapter(
            "chemistry-uniform",
            args.chem_uniform_run,
            args.chem_uniform_adapter,
            args.chem_uniform_step,
        ),
    ]
    row = load_question(args.dataset, args.row)
    positions = parse_positions(args.positions)
    base_path = resolve_hf_path(args.base_model, local_files_only=args.local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(
        base_path, trust_remote_code=True, local_files_only=args.local_files_only
    )
    prompt_ids = tokenizer.apply_chat_template(
        build_messages(row),
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )

    print(f"device={device} cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"gpu={torch.cuda.get_device_name(0)}")
    print(f"base_model={base_path}")
    print(f"question_row={args.row} gold={row.get('answer')} prompt_tokens={prompt_ids.shape[-1]}")
    for spec in specs:
        print(f"{spec.label}: step={spec.step} adapter={spec.adapter_path}")

    if args.dry_run:
        print("dry_run=true; not loading model weights")
        return

    results = []
    for spec in specs:
        print(f"\n[run] {spec.label}")
        results.append(
            run_checkpoint(
                spec,
                args.base_model,
                row,
                layer=args.layer,
                positions=positions,
                device=device,
                dtype=dtype,
                local_files_only=args.local_files_only,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                context_window=args.context_window,
                random_response_positions=args.random_response_positions,
                random_seed=args.random_seed,
            )
        )
        print(f"prediction={results[-1]['prediction']!r}")

    verbalizer = None
    critic = None
    if not args.skip_verbalizer:
        print("\n[load] NLA activation verbalizer")
        verbalizer = DirectNLAVerbalizer(
            args.av_checkpoint,
            args.nla_repo,
            device=device,
            dtype=dtype,
            local_files_only=args.local_files_only,
        )
        if args.ar_checkpoint:
            print("[load] NLA activation reconstructor")
            critic = maybe_load_critic(
                args.ar_checkpoint,
                args.nla_repo,
                device=device,
                dtype=dtype,
                local_files_only=args.local_files_only,
            )
    attach_explanations(
        results,
        verbalizer=verbalizer,
        critic=critic,
        max_new_tokens=args.nla_max_new_tokens,
        temperature=args.nla_temperature,
        top_p=args.nla_top_p,
    )

    payload = {
        "base_model": str(base_path),
        "av_checkpoint": None if args.skip_verbalizer else args.av_checkpoint,
        "ar_checkpoint": args.ar_checkpoint,
        "dataset": str(expand(args.dataset)),
        "row": args.row,
        "gold": row.get("answer"),
        "prompt": row.get("prompt"),
        "system": row.get("system"),
        "layer": args.layer,
        "positions": sorted(positions),
        "results": results,
    }
    out = output_path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {out}")

    for result in results:
        print(f"\n== {result['label']} step {result['step']} pred {result['prediction']} ==")
        print(result["response_text"][:1200])
        for record in result["activations"]:
            print(
                f"- {record['name']} pos={record['token_position']} "
                f"tok={record['token_text']!r} norm={record['norm']:.2f}"
            )
            if record.get("explanation"):
                print(f"  NLA: {record['explanation']}")
            if record.get("ar_cos") is not None:
                print(f"  AR cos={record['ar_cos']:.3f} mse={record['ar_mse']:.3f}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
