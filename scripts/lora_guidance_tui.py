#!/usr/bin/env python3
"""Rich TUI for probing LoRA-scaled RLVR checkpoints on SciKnowEval MCQs.

This uses the weight-space version of classifier-free-style guidance for LoRA
checkpoints:

    W = W_base + gamma * DeltaW_lora

Gamma 0.0 is the base model, gamma 1.0 is the original checkpoint, and gamma
>1.0 amplifies the RLVR update direction. The original checkpoint is never
modified; scaled adapters are cached under --cache-dir by scaling the LoRA B
tensors in adapter_model.safetensors.

Examples:
    python scripts/lora_guidance_tui.py \
        --checkpoint collapsed=/path/to/run/global_step_500 \
        --checkpoint kl1=/path/to/other/global_step_405 \
        --dataset chemistry \
        --gammas 0,0.5,1,1.5,2

Commands in the UI:
    n / p          next / previous question
    g <i>          goto question index
    d / d <i>      list / switch split (train/test)
    c / c <i>      list / switch checkpoint
    m / m <i>      list / switch gamma
    s              sample active question with active checkpoint/gamma
    sa             sample active question across all gammas for active ckpt
    b <N>          sample N random questions with active checkpoint/gamma
    ba <N>         sample N random questions across all gammas for active ckpt
    ] / [          next / previous sampled response in the response browser
    o <i>          open sampled response index
    q              quit
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# vLLM's worker subprocess must use spawn on this cluster.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


SYSTEM_PROMPT = (
    "\nGiven a question and four options, please select the right answer. "
    "Respond in the following format:\n<reasoning>\n...\n</reasoning>\n<answer>\n...\n</answer>\n\n"
    "For the answer, only output the letter corresponding to the correct option (A, B, C, or D), "
    "and nothing else. Do not restate the answer text. For example, if the answer is \"A\", just output:\n"
    "<answer>\nA\n</answer>\n"
)


@dataclass
class QuestionRow:
    idx: int
    split: str
    prompt: str
    answer: str
    raw: dict[str, Any]


@dataclass
class SplitDataset:
    name: str
    path: Path
    rows: list[QuestionRow]


@dataclass
class CheckpointSpec:
    name: str
    raw: str
    model_for_vllm: str
    tokenizer_path: str
    adapter_path: str | None
    display: str


@dataclass
class GuidedVariant:
    checkpoint_name: str
    gamma: float
    adapter_path: str | None
    lora_request_key: str


@dataclass
class GeneratedSample:
    result_idx: int
    checkpoint: str
    gamma: float
    split: str
    row_pos: int
    row_idx: int
    sample_i: int
    gold: str
    pred: str | None
    reward: float
    strict_format: bool
    output: str
    prompt: str


def parse_named(value: str) -> tuple[str, str]:
    if "=" not in value:
        path = value
        return Path(value).name or value, path
    name, path = value.split("=", 1)
    name = name.strip()
    path = path.strip()
    if not name or not path:
        raise argparse.ArgumentTypeError(f"Invalid NAME=VALUE: {value!r}")
    return name, path


def parse_gammas(raw: str) -> list[float]:
    values: list[float] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        val = float(part)
        if val < 0:
            raise argparse.ArgumentTypeError("LoRA gamma must be >= 0 for this script")
        values.append(val)
    if not values:
        raise argparse.ArgumentTypeError("At least one gamma is required")
    return values


def sanitize_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "item"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.expanduser().resolve().open() as f:
        return [json.loads(line) for line in f if line.strip()]


def load_split(dataset_dir: Path, split: str) -> SplitDataset:
    path = dataset_dir / f"{split}.json"
    rows: list[QuestionRow] = []
    for i, raw in enumerate(load_jsonl(path)):
        if "prompt" not in raw or "answer" not in raw:
            continue
        rows.append(
            QuestionRow(
                idx=int(raw.get("idx", i)),
                split=split,
                prompt=str(raw["prompt"]),
                answer=str(raw["answer"]).strip(),
                raw=raw,
            )
        )
    if not rows:
        raise SystemExit(f"No usable rows in {path}")
    return SplitDataset(name=split, path=path, rows=rows)


def resolve_checkpoint(
    name: str,
    raw: str,
    base_model: str,
    cache_root: Path,
    sft_lora_alpha: int,
) -> CheckpointSpec:
    raw = raw.strip()
    if raw.lower() in {"base", "none", "baseline"}:
        return CheckpointSpec(
            name=name,
            raw=raw,
            model_for_vllm=base_model,
            tokenizer_path=base_model,
            adapter_path=None,
            display=base_model,
        )

    path = Path(raw).expanduser().resolve()
    if not path.exists():
        raise SystemExit(f"Checkpoint {name!r} does not exist: {path}")

    from scripts.eval_checkpoint_permuted import detect_checkpoint_kind, get_eval_assets

    kind = detect_checkpoint_kind(path)
    if kind in {"grpo", "sft"}:
        assets = get_eval_assets(path, kind, cache_root / sanitize_name(name), base_model, sft_lora_alpha)
        return CheckpointSpec(
            name=name,
            raw=str(path),
            model_for_vllm=base_model,
            tokenizer_path=assets["tokenizer_path"],
            adapter_path=assets["adapter_path"],
            display=f"{base_model} + {assets['adapter_path']}",
        )

    if (path / "adapter_config.json").exists() and (path / "adapter_model.safetensors").exists():
        return CheckpointSpec(
            name=name,
            raw=str(path),
            model_for_vllm=base_model,
            tokenizer_path=base_model,
            adapter_path=str(path),
            display=f"{base_model} + {path}",
        )

    return CheckpointSpec(
        name=name,
        raw=str(path),
        model_for_vllm=str(path),
        tokenizer_path=str(path),
        adapter_path=None,
        display=str(path),
    )


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def make_scaled_adapter(adapter_path: str, out_dir: Path, gamma: float) -> str:
    src = Path(adapter_path).expanduser().resolve()
    cfg_path = src / "adapter_config.json"
    weights_path = src / "adapter_model.safetensors"
    if not cfg_path.exists() or not weights_path.exists():
        raise SystemExit(f"Adapter is missing config or weights: {src}")

    out_dir.mkdir(parents=True, exist_ok=True)
    with cfg_path.open() as f:
        cfg = json.load(f)
    cfg["inference_mode"] = True
    cfg["_lora_guidance_gamma"] = gamma

    with (out_dir / "adapter_config.json").open("w") as f:
        json.dump(cfg, f, indent=2)
    out_weights = out_dir / "adapter_model.safetensors"
    if abs(gamma - 1.0) < 1e-12:
        _link_or_copy(weights_path, out_weights)
    elif not out_weights.exists():
        from safetensors.torch import load_file, save_file

        tensors = load_file(str(weights_path))
        scaled = {}
        for key, tensor in tensors.items():
            if "lora_B" in key:
                scaled[key] = tensor * gamma
            else:
                scaled[key] = tensor
        save_file(scaled, str(out_weights))
    return str(out_dir)


def build_variants(
    checkpoints: list[CheckpointSpec],
    gammas: list[float],
    cache_dir: Path,
) -> dict[tuple[str, float], GuidedVariant]:
    variants: dict[tuple[str, float], GuidedVariant] = {}
    for ckpt in checkpoints:
        for gamma in gammas:
            key = f"{sanitize_name(ckpt.name)}__g{str(gamma).replace('.', 'p')}"
            if ckpt.adapter_path is None or abs(gamma) < 1e-12:
                adapter = None
            else:
                adapter = make_scaled_adapter(
                    ckpt.adapter_path,
                    cache_dir / "scaled_adapters" / key,
                    gamma,
                )
            variants[(ckpt.name, gamma)] = GuidedVariant(
                checkpoint_name=ckpt.name,
                gamma=gamma,
                adapter_path=adapter,
                lora_request_key=key,
            )
    return variants


def extract_answer_letter(text: str) -> str | None:
    match = re.search(r"<answer>\s*(IDK|[ABCD])\s*</answer>", text)
    if match:
        return match.group(1)
    fallback = re.search(r"\b(IDK|[ABCD])\b", text)
    return fallback.group(1) if fallback else None


def is_strict_format(text: str) -> bool:
    return re.search(r"<answer>\s*(A|B|C|D)\s*</answer>\s*$", text) is not None


def short(text: str, limit: int) -> str:
    text = text.replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 3] + "..."


class GuidanceEngine:
    def __init__(
        self,
        checkpoints: list[CheckpointSpec],
        variants: dict[tuple[str, float], GuidedVariant],
        base_model: str,
        tokenizer_path: str,
        max_model_len: int,
        gpu_memory_utilization: float,
        dtype: str,
        tensor_parallel_size: int,
        batch_size: int,
        max_lora_rank: int,
        enable_thinking: bool,
    ):
        self.checkpoints = checkpoints
        self.variants = variants
        self.base_model = base_model
        self.tokenizer_path = tokenizer_path
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.dtype = dtype
        self.tensor_parallel_size = tensor_parallel_size
        self.batch_size = batch_size
        self.max_lora_rank = max_lora_rank
        self.enable_thinking = enable_thinking
        self._llm = None
        self._tokenizer = None
        self._lora_requests: dict[tuple[str, float], Any] = {}
        self._sampling_params_cache: dict[tuple[float, float, int, int], Any] = {}

    def load(self, console: Console | None = None) -> None:
        if self._llm is not None:
            return
        if console:
            console.print(f"[cyan]loading tokenizer from {self.tokenizer_path}[/cyan]")
        from transformers import AutoTokenizer
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path, trust_remote_code=True)
        any_lora = any(v.adapter_path for v in self.variants.values())
        kwargs = {
            "model": self.base_model,
            "tokenizer": self.tokenizer_path,
            "max_model_len": self.max_model_len,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "dtype": self.dtype,
            "trust_remote_code": True,
            "enforce_eager": True,
            "enable_lora": any_lora,
        }
        if self.tensor_parallel_size > 0:
            kwargs["tensor_parallel_size"] = self.tensor_parallel_size
        if any_lora:
            kwargs["max_lora_rank"] = self.max_lora_rank
        if console:
            console.print(f"[cyan]constructing vLLM engine for {self.base_model}[/cyan]")
        self._llm = LLM(**kwargs)

        lora_id = 1
        for key, variant in self.variants.items():
            if variant.adapter_path:
                self._lora_requests[key] = LoRARequest(
                    variant.lora_request_key,
                    lora_id,
                    variant.adapter_path,
                )
                lora_id += 1

    def render_prompt(self, question: str) -> str:
        self.load()
        assert self._tokenizer is not None
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        try:
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        except TypeError:
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def sampling_params(self, temperature: float, top_p: float, max_tokens: int, n: int) -> Any:
        key = (temperature, top_p, max_tokens, n)
        cached = self._sampling_params_cache.get(key)
        if cached is not None:
            return cached
        from vllm import SamplingParams

        params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            n=n,
        )
        self._sampling_params_cache[key] = params
        return params

    def generate(
        self,
        ckpt: CheckpointSpec,
        gamma: float,
        rows: list[tuple[int, QuestionRow]],
        temperature: float,
        top_p: float,
        max_tokens: int,
        n: int,
        console: Console,
    ) -> list[GeneratedSample]:
        self.load(console)
        assert self._llm is not None
        params = self.sampling_params(temperature, top_p, max_tokens, n)
        lora_request = self._lora_requests.get((ckpt.name, gamma))
        samples: list[GeneratedSample] = []
        next_idx = 0
        for offset in range(0, len(rows), self.batch_size):
            chunk = rows[offset: offset + self.batch_size]
            prompts = [self.render_prompt(row.prompt) for _, row in chunk]
            outs = self._llm.generate(
                prompts,
                params,
                use_tqdm=False,
                lora_request=lora_request,
            )
            for (row_pos, row), prompt, out in zip(chunk, prompts, outs):
                for sample_i, completion in enumerate(out.outputs):
                    text = completion.text
                    pred = extract_answer_letter(text)
                    reward = float(pred == row.answer)
                    samples.append(
                        GeneratedSample(
                            result_idx=next_idx,
                            checkpoint=ckpt.name,
                            gamma=gamma,
                            split=row.split,
                            row_pos=row_pos,
                            row_idx=row.idx,
                            sample_i=sample_i,
                            gold=row.answer,
                            pred=pred,
                            reward=reward,
                            strict_format=is_strict_format(text),
                            output=text,
                            prompt=prompt,
                        )
                    )
                    next_idx += 1
            if len(rows) > self.batch_size:
                console.print(f"[dim]generated {min(offset + len(chunk), len(rows))}/{len(rows)} prompts[/dim]")
        return samples


def render_header(
    console: Console,
    dataset_name: str,
    splits: list[SplitDataset],
    checkpoints: list[CheckpointSpec],
    gammas: list[float],
    split_i: int,
    ckpt_i: int,
    gamma_i: int,
    row_i_by_split: dict[int, int],
    browser: list[GeneratedSample],
    browser_i: int,
) -> None:
    split = splits[split_i]
    row_i = row_i_by_split[split_i]
    ckpt = checkpoints[ckpt_i]
    gamma = gammas[gamma_i]
    console.clear()
    body = (
        f"dataset    {dataset_name} / split [{split_i}] {split.name}\n"
        f"checkpoint [{ckpt_i}] {ckpt.name}\n"
        f"gamma      [{gamma_i}] {gamma:g}\n"
        f"question   {row_i + 1}/{len(split.rows)}  idx={split.rows[row_i].idx}\n"
        f"responses  {len(browser)}"
    )
    if browser:
        body += f"  open={browser_i + 1}/{len(browser)}"
    console.print(Panel(body, title="LoRA Guidance Probe", border_style="cyan"))


def render_question(console: Console, row: QuestionRow) -> None:
    meta = f"split={row.split}  idx={row.idx}  gold={row.answer}"
    console.print(Panel(meta, title="Question", border_style="blue"))
    console.print(Panel(Text(row.prompt, overflow="fold"), border_style="blue"))


def render_sample(console: Console, sample: GeneratedSample) -> None:
    style = "green" if sample.reward else "red"
    meta = (
        f"result={sample.result_idx}  ckpt={sample.checkpoint}  gamma={sample.gamma:g}  "
        f"split={sample.split}  row_pos={sample.row_pos}  row_idx={sample.row_idx}  "
        f"sample={sample.sample_i}  gold={sample.gold}  pred={sample.pred}  "
        f"reward={sample.reward:.0f}  strict_format={int(sample.strict_format)}"
    )
    console.print(Panel(meta, title="Sampled Response", border_style=style))
    console.print(Panel(Text(sample.output, overflow="fold"), border_style=style))


def list_choices(console: Console, title: str, names: list[str], active: int) -> None:
    table = Table(title=title, box=box.SQUARE)
    table.add_column("i", justify="right")
    table.add_column("name")
    for i, name in enumerate(names):
        table.add_row(str(i), name, style="bold cyan" if i == active else None)
    console.print(table)


def render_checkpoint_table(console: Console, checkpoints: list[CheckpointSpec], active: int) -> None:
    table = Table(title="Checkpoints", box=box.SQUARE)
    table.add_column("i", justify="right")
    table.add_column("name")
    table.add_column("adapter/display", overflow="fold")
    for i, ckpt in enumerate(checkpoints):
        adapter = ckpt.adapter_path or ckpt.display
        table.add_row(str(i), ckpt.name, str(adapter), style="bold cyan" if i == active else None)
    console.print(table)


def summarize_samples(console: Console, samples: list[GeneratedSample], title: str) -> None:
    if not samples:
        console.print("[yellow]No samples.[/yellow]")
        return
    rewards = [s.reward for s in samples]
    preds = Counter(s.pred for s in samples)
    by_gamma: dict[float, list[GeneratedSample]] = {}
    for sample in samples:
        by_gamma.setdefault(sample.gamma, []).append(sample)

    table = Table(title=title, box=box.SQUARE)
    table.add_column("gamma", justify="right")
    table.add_column("n", justify="right")
    table.add_column("reward", justify="right")
    table.add_column("strict", justify="right")
    table.add_column("pred counts")
    for gamma, group in sorted(by_gamma.items()):
        pred_counts = Counter(s.pred for s in group)
        table.add_row(
            f"{gamma:g}",
            str(len(group)),
            f"{sum(s.reward for s in group) / len(group):.3f}",
            f"{sum(1 for s in group if s.strict_format) / len(group):.3f}",
            ", ".join(f"{k}:{v}" for k, v in sorted(pred_counts.items(), key=lambda kv: str(kv[0]))),
        )
    console.print(table)
    console.print(
        f"[dim]overall reward={sum(rewards) / len(rewards):.3f}; "
        f"preds={dict(preds)}[/dim]"
    )


def save_samples(output_dir: Path, samples: list[GeneratedSample], label: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = output_dir / f"{stamp}_{sanitize_name(label)}.jsonl"
    with path.open("w") as f:
        for s in samples:
            f.write(json.dumps(s.__dict__, ensure_ascii=True) + "\n")
    return path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", action="append", type=parse_named, required=True,
                    help="Checkpoint as NAME=PATH. Use NAME=base for the base model.")
    ap.add_argument("--dataset", default="chemistry",
                    help="Dataset dir under ourdatasets/sciknoweval, e.g. chemistry or chemistry-A")
    ap.add_argument("--data-root", type=Path, default=PROJECT_ROOT)
    ap.add_argument("--base-model", default="Qwen/Qwen3-8B")
    ap.add_argument("--gammas", type=parse_gammas, default=parse_gammas("0,0.5,1,1.5,2"))
    ap.add_argument("--cache-dir", type=Path,
                    default=Path("/home/mila/a/aghajohm/scratch/lora_guidance_tui_cache"))
    ap.add_argument("--output-dir", type=Path,
                    default=Path("/home/mila/a/aghajohm/scratch/lora_guidance_tui_outputs"))
    ap.add_argument("--sft-lora-alpha", type=int, default=64)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--tensor-parallel-size", type=int, default=0)
    ap.add_argument("--max-lora-rank", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--n-samples", type=int, default=1)
    ap.add_argument("--enable-thinking", action="store_true",
                    help="Enable tokenizer chat-template thinking mode if supported.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    console = Console()
    rng = random.Random(args.seed)

    data_root = args.data_root.expanduser().resolve()
    dataset_dir = data_root / "ourdatasets" / "sciknoweval" / args.dataset
    if not dataset_dir.exists():
        raise SystemExit(f"Dataset directory does not exist: {dataset_dir}")
    splits = [load_split(dataset_dir, "train"), load_split(dataset_dir, "test")]

    cache_dir = args.cache_dir.expanduser().resolve()
    checkpoints = [
        resolve_checkpoint(name, path, args.base_model, cache_dir / "checkpoint_assets", args.sft_lora_alpha)
        for name, path in args.checkpoint
    ]
    variants = build_variants(checkpoints, args.gammas, cache_dir)
    tokenizer_path = next((c.tokenizer_path for c in checkpoints if c.tokenizer_path), args.base_model)
    engine = GuidanceEngine(
        checkpoints=checkpoints,
        variants=variants,
        base_model=args.base_model,
        tokenizer_path=tokenizer_path,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        tensor_parallel_size=args.tensor_parallel_size,
        batch_size=args.batch_size,
        max_lora_rank=args.max_lora_rank,
        enable_thinking=args.enable_thinking,
    )

    split_i = 0
    ckpt_i = 0
    gamma_i = min(range(len(args.gammas)), key=lambda i: abs(args.gammas[i] - 1.0))
    row_i_by_split = {i: 0 for i in range(len(splits))}
    browser: list[GeneratedSample] = []
    browser_i = 0

    def active_rows(n: int | None = None) -> list[tuple[int, QuestionRow]]:
        split = splits[split_i]
        if n is None:
            row_i = row_i_by_split[split_i]
            return [(row_i, split.rows[row_i])]
        n = max(1, min(n, len(split.rows)))
        positions = rng.sample(range(len(split.rows)), n)
        return [(pos, split.rows[pos]) for pos in positions]

    def renumber(samples: list[GeneratedSample]) -> list[GeneratedSample]:
        for i, sample in enumerate(samples):
            sample.result_idx = i
        return samples

    while True:
        split = splits[split_i]
        row_i = row_i_by_split[split_i]
        ckpt = checkpoints[ckpt_i]
        gamma = args.gammas[gamma_i]
        render_header(
            console, args.dataset, splits, checkpoints, args.gammas,
            split_i, ckpt_i, gamma_i, row_i_by_split, browser, browser_i,
        )
        render_question(console, split.rows[row_i])
        if browser:
            browser_i = max(0, min(browser_i, len(browser) - 1))
            render_sample(console, browser[browser_i])
        console.print(Text("n/p  g <i>  d [i]  c [i]  m [i]  s  sa  b <N>  ba <N>  [/]/o <i>  h  q", style="dim"))
        try:
            cmd = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if cmd in {"q", "quit", "exit"}:
            break
        if cmd in {"h", "help", "?"}:
            console.print(Text(__doc__ or "", overflow="fold"))
            input("press Enter to continue... ")
            continue
        if cmd in {"", "n", "next"}:
            row_i_by_split[split_i] = min(row_i + 1, len(split.rows) - 1)
            continue
        if cmd in {"p", "prev"}:
            row_i_by_split[split_i] = max(row_i - 1, 0)
            continue
        if cmd.startswith("g "):
            try:
                row_i_by_split[split_i] = max(0, min(int(cmd.split()[1]), len(split.rows) - 1))
            except (ValueError, IndexError):
                console.print("[red]usage: g <index>[/red]")
                input("press Enter to continue... ")
            continue
        if cmd == "d":
            list_choices(console, "Splits", [f"{s.name} ({len(s.rows)} rows)" for s in splits], split_i)
            input("press Enter to continue... ")
            continue
        if cmd.startswith("d "):
            try:
                split_i = max(0, min(int(cmd.split()[1]), len(splits) - 1))
            except (ValueError, IndexError):
                console.print("[red]usage: d <index>[/red]")
                input("press Enter to continue... ")
            continue
        if cmd == "c":
            render_checkpoint_table(console, checkpoints, ckpt_i)
            input("press Enter to continue... ")
            continue
        if cmd.startswith("c "):
            try:
                ckpt_i = max(0, min(int(cmd.split()[1]), len(checkpoints) - 1))
            except (ValueError, IndexError):
                console.print("[red]usage: c <index>[/red]")
                input("press Enter to continue... ")
            continue
        if cmd == "m":
            list_choices(console, "Gammas", [f"{g:g}" for g in args.gammas], gamma_i)
            input("press Enter to continue... ")
            continue
        if cmd.startswith("m "):
            try:
                gamma_i = max(0, min(int(cmd.split()[1]), len(args.gammas) - 1))
            except (ValueError, IndexError):
                console.print("[red]usage: m <index>[/red]")
                input("press Enter to continue... ")
            continue
        if cmd == "s":
            console.print(f"[cyan]sampling {ckpt.name} gamma={gamma:g} on current question...[/cyan]")
            browser = renumber(engine.generate(
                ckpt, gamma, active_rows(), args.temperature, args.top_p,
                args.max_tokens, args.n_samples, console,
            ))
            browser_i = 0
            summarize_samples(console, browser, "Current-question summary")
            input("press Enter to continue... ")
            continue
        if cmd == "sa":
            all_samples: list[GeneratedSample] = []
            rows = active_rows()
            for g in args.gammas:
                console.print(f"[cyan]sampling {ckpt.name} gamma={g:g} on current question...[/cyan]")
                all_samples.extend(engine.generate(
                    ckpt, g, rows, args.temperature, args.top_p,
                    args.max_tokens, args.n_samples, console,
                ))
            browser = renumber(all_samples)
            browser_i = 0
            summarize_samples(console, browser, "Current-question all-gamma summary")
            input("press Enter to continue... ")
            continue
        if cmd.startswith("b ") or cmd.startswith("ba "):
            parts = cmd.split()
            try:
                n = int(parts[1])
            except (ValueError, IndexError):
                console.print("[red]usage: b <N> or ba <N>[/red]")
                input("press Enter to continue... ")
                continue
            rows = active_rows(n)
            all_samples = []
            if parts[0] == "ba":
                gamma_list = args.gammas
            else:
                gamma_list = [gamma]
            for g in gamma_list:
                console.print(
                    f"[cyan]sampling {len(rows)} {split.name} questions with "
                    f"{ckpt.name} gamma={g:g}...[/cyan]"
                )
                all_samples.extend(engine.generate(
                    ckpt, g, rows, args.temperature, args.top_p,
                    args.max_tokens, args.n_samples, console,
                ))
            browser = renumber(all_samples)
            browser_i = 0
            summarize_samples(console, browser, "Batch summary")
            out_path = save_samples(
                args.output_dir.expanduser().resolve(),
                browser,
                f"{args.dataset}_{split.name}_{ckpt.name}_batch",
            )
            console.print(f"[dim]wrote samples to {out_path}[/dim]")
            input("press Enter to continue... ")
            continue
        if cmd in {"]", "next-response"}:
            if browser:
                browser_i = min(browser_i + 1, len(browser) - 1)
                sample = browser[browser_i]
                if sample.split == split.name:
                    row_i_by_split[split_i] = sample.row_pos
            continue
        if cmd in {"[", "prev-response"}:
            if browser:
                browser_i = max(browser_i - 1, 0)
                sample = browser[browser_i]
                if sample.split == split.name:
                    row_i_by_split[split_i] = sample.row_pos
            continue
        if cmd.startswith("o "):
            try:
                browser_i = max(0, min(int(cmd.split()[1]), len(browser) - 1))
                sample = browser[browser_i]
                for i, candidate in enumerate(splits):
                    if candidate.name == sample.split:
                        split_i = i
                        row_i_by_split[split_i] = sample.row_pos
                        break
            except (ValueError, IndexError):
                console.print("[red]usage: o <response_index>[/red]")
                input("press Enter to continue... ")
            continue
        console.print(f"[red]unknown command: {cmd!r}[/red]")
        input("press Enter to continue... ")


if __name__ == "__main__":
    main()
