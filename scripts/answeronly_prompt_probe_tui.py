#!/usr/bin/env python3
"""Rich TUI for probing answer-only GRPO checkpoints under prompt swaps.

This is for checkpoints trained with ANSWER_ONLY_PROMPT=True and
STRICT_ANSWER_ONLY=True. It loads a chemistry MCQ split, renders each row under
several system prompts, and samples through one shared vLLM engine so the same
checkpoint can be inspected under:

  - the exact answer-only training prompt
  - a neutral answer-tag prompt with no reasoning prohibition
  - the repo-standard <reasoning>...</reasoning><answer>...</answer> prompt

Examples:
    python scripts/answeronly_prompt_probe_tui.py \
        --checkpoint ao=/home/mila/a/aghajohm/scratch/ttrl_runs/GRPO-chemistry-aolr1e5-seed0-lr1e-5-temp0.7/lora_archive/global_step_800

    python scripts/answeronly_prompt_probe_tui.py \
        --checkpoint ao=/home/mila/a/aghajohm/scratch/ttrl_runs/GRPO-chemistry-answeronly_strict-seed1-lr3e-5-temp0.7 \
        --temperature 0.7 --max-tokens 2048

Commands:
    n / p          next / previous row
    r              random row
    g <i>          goto row index
    c / c <i>      list / switch checkpoint
    m / m <i>      list / switch prompt mode
    sp             show active system prompt
    rp             show active rendered chat prompt
    gen [N]        generate active row N times with active prompt mode
    cmp [N]        generate active row N times under all prompt modes
    b <N>          sample N rows with active prompt mode
    ba <N>         sample N rows under all prompt modes
    collide [N]    sample N matched rows and show prompt choice collisions
    cm [N]         alias for collide
    temp <x>       update temperature
    top_p <x>      update top_p
    max <N>        update max_tokens
    q              quit
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Callable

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


DEFAULT_MCQ_SYSTEM_PROMPT = (
    "\nGiven a question and four options, please select the right answer. "
    "Respond in the following format:\n<reasoning>\n...\n</reasoning>\n<answer>\n...\n</answer>\n\n"
    "For the answer, only output the letter corresponding to the correct option (A, B, C, or D), "
    "and nothing else. Do not restate the answer text. For example, if the answer is \"A\", just output:\n"
    "<answer>\nA\n</answer>\n"
)

ANSWER_ONLY_SYSTEM_PROMPT = (
    "\nGiven a question and four options, please select the right answer. "
    "Do not write reasoning or any other text. Respond with only one XML answer tag "
    "containing the letter corresponding to the correct option.\n\n"
    "The entire response must have exactly this form:\n"
    "<answer>A</answer>\n\n"
    "Replace A with the correct option letter (A, B, C, or D). Do not restate the answer text."
)

NEUTRAL_ANSWER_TAG_SYSTEM_PROMPT = (
    "\nGiven a question and four options, please select the right answer. "
    "Provide the selected option inside <answer> and </answer> tags.\n\n"
    "For the answer, only output the letter corresponding to the correct option "
    "(A, B, C, or D), and nothing else. Do not restate the answer text. "
    "For example, if the answer is \"A\", just output:\n"
    "<answer>\nA\n</answer>\n"
)

ANSWER_RE = re.compile(r"<answer>\s*(IDK|[A-D])\s*</answer>", re.IGNORECASE | re.DOTALL)
FALLBACK_ANSWER_RE = re.compile(r"\b(IDK|[A-D])\b", re.IGNORECASE)
STRICT_ANSWER_ONLY_RE = re.compile(
    r"^\s*<answer>\s*(IDK|[A-D])\s*</answer>\s*$",
    re.IGNORECASE | re.DOTALL,
)
REASON_SUFFIX_RE = re.compile(r"\n?Please reason step by step\.?\s*$", re.IGNORECASE)


@dataclass
class MCQExample:
    row_i: int
    idx: Any
    prompt: str
    answer: str
    system: str | None
    raw: dict[str, Any]


@dataclass
class MCQDataset:
    name: str
    path: Path
    rows: list[MCQExample]


@dataclass
class CheckpointSpec:
    name: str
    raw: str
    model_for_vllm: str
    tokenizer_path: str
    adapter_path: str | None
    display: str


@dataclass
class PromptMode:
    name: str
    description: str
    system_prompt: str
    user_transform: Callable[[str], str]

    def user_prompt(self, row_prompt: str) -> str:
        return self.user_transform(row_prompt)


@dataclass
class GenerationResult:
    row: MCQExample
    checkpoint: str
    prompt_mode: str
    response: str
    pred: str | None
    correct: bool
    has_answer_tag: bool
    strict_answer_only: bool
    has_reasoning_tag: bool
    has_think_tag: bool
    finish_reason: str | None
    prompt_chars: int
    response_chars: int


def parse_named(value: str) -> tuple[str, str]:
    if "=" not in value:
        path = value
        name = Path(value).name or value
        return name, path
    name, path = value.split("=", 1)
    name = name.strip()
    path = path.strip()
    if not name or not path:
        raise argparse.ArgumentTypeError(f"Invalid NAME=VALUE: {value!r}")
    return name, path


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.expanduser().resolve().open() as f:
        return [json.loads(line) for line in f if line.strip()]


def resolve_dataset_path(args: argparse.Namespace) -> Path:
    if args.dataset_path is not None:
        return args.dataset_path
    return args.data_root / "ourdatasets" / "sciknoweval" / args.dataset / f"{args.split}.json"


def load_dataset(name: str, path: Path) -> MCQDataset:
    path = path.expanduser().resolve()
    rows: list[MCQExample] = []
    for row_i, item in enumerate(load_jsonl(path)):
        prompt = item.get("prompt")
        answer = item.get("answer") or item.get("reward_model", {}).get("ground_truth")
        if not isinstance(prompt, str) or not isinstance(answer, str):
            continue
        rows.append(
            MCQExample(
                row_i=row_i,
                idx=item.get("idx", row_i),
                prompt=prompt,
                answer=answer.strip().upper(),
                system=item.get("system") if isinstance(item.get("system"), str) else None,
                raw=item,
            )
        )
    if not rows:
        raise SystemExit(f"No usable MCQ rows with prompt/answer fields in {path}")
    return MCQDataset(name=name, path=path, rows=rows)


def sanitize_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "item"


def step_num(path: Path) -> int:
    match = re.search(r"global_step_(\d+)$", path.name)
    return int(match.group(1)) if match else -1


def detect_adapter_dir(path: Path) -> bool:
    return (path / "adapter_config.json").exists() and (
        (path / "adapter_model.safetensors").exists()
        or (path / "adapter_model.bin").exists()
    )


def latest_valid_step(run_dir: Path) -> tuple[Path, str] | None:
    from scripts.eval_checkpoint_permuted import detect_checkpoint_kind

    candidates: list[tuple[Path, str]] = []
    for step_dir in run_dir.glob("global_step_*"):
        if not step_dir.is_dir():
            continue
        kind = detect_checkpoint_kind(step_dir)
        if kind is not None:
            candidates.append((step_dir, kind))
    if not candidates:
        return None
    return sorted(candidates, key=lambda item: step_num(item[0]))[-1]


def latest_lora_archive_adapter(run_dir: Path) -> Path | None:
    archive = run_dir / "lora_archive"
    if not archive.exists():
        return None
    adapters = [p for p in archive.glob("global_step_*") if p.is_dir() and detect_adapter_dir(p)]
    if not adapters:
        return None
    return sorted(adapters, key=step_num)[-1]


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

    if detect_adapter_dir(path):
        return CheckpointSpec(
            name=name,
            raw=str(path),
            model_for_vllm=base_model,
            tokenizer_path=base_model,
            adapter_path=str(path),
            display=f"{base_model} + {path}",
        )

    from scripts.eval_checkpoint_permuted import detect_checkpoint_kind, get_eval_assets

    kind = detect_checkpoint_kind(path) if path.is_dir() else None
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

    if path.is_dir():
        latest_step = latest_valid_step(path)
        if latest_step is not None:
            step_dir, step_kind = latest_step
            assets = get_eval_assets(
                step_dir,
                step_kind,
                cache_root / sanitize_name(name),
                base_model,
                sft_lora_alpha,
            )
            return CheckpointSpec(
                name=name,
                raw=str(path),
                model_for_vllm=base_model,
                tokenizer_path=assets["tokenizer_path"],
                adapter_path=assets["adapter_path"],
                display=f"{base_model} + {assets['adapter_path']} (latest from {path.name})",
            )

        archive_adapter = latest_lora_archive_adapter(path)
        if archive_adapter is not None:
            return CheckpointSpec(
                name=name,
                raw=str(path),
                model_for_vllm=base_model,
                tokenizer_path=base_model,
                adapter_path=str(archive_adapter),
                display=f"{base_model} + {archive_adapter} (latest lora_archive)",
            )

    return CheckpointSpec(
        name=name,
        raw=str(path),
        model_for_vllm=str(path),
        tokenizer_path=str(path),
        adapter_path=None,
        display=str(path),
    )


def answer_only_user_prompt(prompt: str) -> str:
    return REASON_SUFFIX_RE.sub("\nOutput only the final answer tag.", prompt).strip()


def strip_reason_suffix(prompt: str) -> str:
    return REASON_SUFFIX_RE.sub("", prompt).strip()


def keep_user_prompt(prompt: str) -> str:
    return prompt


def make_prompt_modes() -> list[PromptMode]:
    return [
        PromptMode(
            name="answer_only_train",
            description="exact ANSWER_ONLY_PROMPT training prompt and user suffix rewrite",
            system_prompt=ANSWER_ONLY_SYSTEM_PROMPT,
            user_transform=answer_only_user_prompt,
        ),
        PromptMode(
            name="neutral_answer_tag",
            description="answer-tag format, with no reasoning ban and no reasoning request",
            system_prompt=NEUTRAL_ANSWER_TAG_SYSTEM_PROMPT,
            user_transform=strip_reason_suffix,
        ),
        PromptMode(
            name="reasoning_tags",
            description="repo-standard <reasoning> then <answer> prompt",
            system_prompt=DEFAULT_MCQ_SYSTEM_PROMPT,
            user_transform=keep_user_prompt,
        ),
    ]


def extract_answer_letter(text: str) -> tuple[str | None, bool]:
    match = ANSWER_RE.search(text)
    if match:
        return match.group(1).upper(), True
    fallback = FALLBACK_ANSWER_RE.search(text)
    return (fallback.group(1).upper(), False) if fallback else (None, False)


def has_tag_pair(text: str, tag: str) -> bool:
    return re.search(rf"<{tag}>\s*.+?\s*</{tag}>", text, re.IGNORECASE | re.DOTALL) is not None


def short(text: str, limit: int) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    return compact if len(compact) <= limit else compact[: limit - 3] + "..."


class PromptSwapEngine:
    def __init__(
        self,
        checkpoints: list[CheckpointSpec],
        base_model: str,
        max_model_len: int,
        gpu_memory_utilization: float,
        dtype: str,
        tensor_parallel_size: int,
        max_lora_rank: int,
        batch_size: int,
        temperature: float,
        top_p: float,
        max_tokens: int,
        enable_thinking: bool,
        output_path: Path | None,
    ):
        self.checkpoints = checkpoints
        self.base_model = base_model
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.dtype = dtype
        self.tensor_parallel_size = tensor_parallel_size
        self.max_lora_rank = max_lora_rank
        self.batch_size = batch_size
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.output_path = output_path
        self._llm = None
        self._tokenizer = None
        self._lora_requests: dict[str, Any] = {}

    def engine_paths(self) -> tuple[str, str, bool]:
        any_lora = any(c.adapter_path for c in self.checkpoints)
        adapter_base_models = {c.model_for_vllm for c in self.checkpoints if c.adapter_path}
        if len(adapter_base_models) > 1:
            raise SystemExit(f"Cannot mix LoRA adapters from different base models: {adapter_base_models}")

        if any_lora:
            model_path = adapter_base_models.pop() if adapter_base_models else self.base_model
            tokenizer_path = next((c.tokenizer_path for c in self.checkpoints if c.adapter_path), self.base_model)
        else:
            full_models = {c.model_for_vllm for c in self.checkpoints}
            if len(full_models) != 1:
                raise SystemExit(f"Cannot load multiple full model paths in one vLLM engine: {full_models}")
            only = self.checkpoints[0]
            model_path = only.model_for_vllm
            tokenizer_path = only.tokenizer_path
        return model_path, tokenizer_path, any_lora

    def load_tokenizer(self, console: Console | None = None) -> None:
        if self._tokenizer is not None:
            return

        from transformers import AutoTokenizer

        _, tokenizer_path, _ = self.engine_paths()
        if console is not None:
            console.print(f"[cyan]loading tokenizer from {tokenizer_path}[/cyan]")
        self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)

    def load(self, console: Console | None = None) -> None:
        if self._llm is not None:
            return

        from vllm import LLM
        from vllm.lora.request import LoRARequest

        model_path, tokenizer_path, any_lora = self.engine_paths()
        self.load_tokenizer(console=console)

        llm_kwargs = {
            "model": model_path,
            "tokenizer": tokenizer_path,
            "max_model_len": self.max_model_len,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "dtype": self.dtype,
            "enforce_eager": True,
            "trust_remote_code": True,
            "enable_lora": any_lora,
        }
        if any_lora:
            llm_kwargs["max_lora_rank"] = self.max_lora_rank
        if self.tensor_parallel_size > 0:
            llm_kwargs["tensor_parallel_size"] = self.tensor_parallel_size
        if console is not None:
            console.print(f"[cyan]constructing vLLM engine for {model_path}[/cyan]")
        self._llm = LLM(**llm_kwargs)

        lora_id = 1
        for ckpt in self.checkpoints:
            if ckpt.adapter_path:
                self._lora_requests[ckpt.name] = LoRARequest(ckpt.name, lora_id, ckpt.adapter_path)
                lora_id += 1

    def sampling_params(self):
        from vllm import SamplingParams

        return SamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
        )

    def render_prompt(self, row: MCQExample, mode: PromptMode) -> str:
        self.load_tokenizer()
        assert self._tokenizer is not None
        messages = [
            {"role": "system", "content": mode.system_prompt},
            {"role": "user", "content": mode.user_prompt(row.prompt)},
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

    def token_count(self, text: str) -> int | None:
        self.load_tokenizer()
        assert self._tokenizer is not None
        try:
            return len(self._tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            return None

    def generate_many(
        self,
        ckpt: CheckpointSpec,
        mode: PromptMode,
        rows: list[MCQExample],
        console: Console | None = None,
    ) -> list[GenerationResult]:
        self.load(console=console)
        assert self._llm is not None

        params = self.sampling_params()
        results: list[GenerationResult] = []
        for offset in range(0, len(rows), self.batch_size):
            chunk = rows[offset : offset + self.batch_size]
            prompts = [self.render_prompt(row, mode) for row in chunk]
            outs = self._llm.generate(
                prompts,
                params,
                use_tqdm=False,
                lora_request=self._lora_requests.get(ckpt.name),
            )
            for row, rendered_prompt, out in zip(chunk, prompts, outs):
                completion = out.outputs[0]
                response = completion.text
                pred, has_answer = extract_answer_letter(response)
                result = GenerationResult(
                    row=row,
                    checkpoint=ckpt.name,
                    prompt_mode=mode.name,
                    response=response,
                    pred=pred,
                    correct=pred == row.answer,
                    has_answer_tag=has_answer,
                    strict_answer_only=STRICT_ANSWER_ONLY_RE.match(response) is not None,
                    has_reasoning_tag=has_tag_pair(response, "reasoning"),
                    has_think_tag=has_tag_pair(response, "think"),
                    finish_reason=getattr(completion, "finish_reason", None),
                    prompt_chars=len(rendered_prompt),
                    response_chars=len(response),
                )
                results.append(result)
                self.write_record(result, rendered_prompt)
            if console is not None and len(rows) > self.batch_size:
                console.print(f"[dim]generated {min(offset + len(chunk), len(rows))}/{len(rows)} rows[/dim]")
        return results

    def generate_samples(
        self,
        ckpt: CheckpointSpec,
        mode: PromptMode,
        row: MCQExample,
        n: int,
        console: Console | None = None,
    ) -> list[GenerationResult]:
        return self.generate_many(ckpt, mode, [row] * n, console=console)

    def write_record(self, result: GenerationResult, rendered_prompt: str) -> None:
        if self.output_path is None:
            return
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "idx": result.row.idx,
            "row_i": result.row.row_i,
            "checkpoint": result.checkpoint,
            "prompt_mode": result.prompt_mode,
            "gold": result.row.answer,
            "pred": result.pred,
            "correct": result.correct,
            "has_answer_tag": result.has_answer_tag,
            "strict_answer_only": result.strict_answer_only,
            "has_reasoning_tag": result.has_reasoning_tag,
            "has_think_tag": result.has_think_tag,
            "finish_reason": result.finish_reason,
            "prompt_chars": result.prompt_chars,
            "response_chars": result.response_chars,
            "question": result.row.prompt,
            "rendered_prompt": rendered_prompt,
            "response": result.response,
        }
        with self.output_path.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def render_header(
    console: Console,
    dataset: MCQDataset,
    checkpoints: list[CheckpointSpec],
    modes: list[PromptMode],
    ckpt_i: int,
    mode_i: int,
    row_i: int,
    engine: PromptSwapEngine,
) -> None:
    console.clear()
    ckpt = checkpoints[ckpt_i]
    mode = modes[mode_i]
    body = (
        f"checkpoint [{ckpt_i}] {ckpt.name}\n"
        f"prompt     [{mode_i}] {mode.name}: {mode.description}\n"
        f"dataset    {dataset.name} ({len(dataset.rows)} rows)\n"
        f"row        {row_i + 1}/{len(dataset.rows)}\n"
        f"sampling   temp={engine.temperature} top_p={engine.top_p} max_tokens={engine.max_tokens}"
    )
    console.print(Panel(body, title="Answer-Only Prompt Swap Probe", border_style="cyan"))


def render_example(console: Console, row: MCQExample) -> None:
    meta = f"idx={row.idx}  gold={row.answer!r}"
    console.print(Panel(meta, title="Row", border_style="blue"))
    console.print(Panel(Text(row.prompt, overflow="fold"), title="Dataset Prompt", border_style="blue"))


def render_generation(console: Console, result: GenerationResult, title: str = "Generation") -> None:
    style = "green" if result.correct else "red"
    meta = (
        f"ckpt={result.checkpoint}  mode={result.prompt_mode}  "
        f"gold={result.row.answer}  pred={result.pred or 'NA'}  "
        f"correct={result.correct}  finish={result.finish_reason or 'NA'}\n"
        f"answer_tag={'yes' if result.has_answer_tag else 'no'}  "
        f"strict_answer_only={'yes' if result.strict_answer_only else 'no'}  "
        f"reasoning_tag={'yes' if result.has_reasoning_tag else 'no'}  "
        f"think_tag={'yes' if result.has_think_tag else 'no'}  "
        f"response_chars={result.response_chars}"
    )
    console.print(Panel(meta, title=title, border_style=style))
    console.print(Panel(Text(result.response, overflow="fold"), title="Response", border_style=style))


def render_generations(console: Console, results: list[GenerationResult]) -> None:
    if not results:
        return
    table = Table(title="Generation Summary", box=box.SQUARE)
    table.add_column("#", justify="right")
    table.add_column("mode")
    table.add_column("pred", justify="center")
    table.add_column("ok", justify="center")
    table.add_column("strict", justify="center")
    table.add_column("reason", justify="center")
    table.add_column("think", justify="center")
    table.add_column("chars", justify="right")
    table.add_column("preview")
    for i, result in enumerate(results, start=1):
        table.add_row(
            str(i),
            result.prompt_mode,
            result.pred or "NA",
            "Y" if result.correct else "N",
            "Y" if result.strict_answer_only else "N",
            "Y" if result.has_reasoning_tag else "N",
            "Y" if result.has_think_tag else "N",
            str(result.response_chars),
            short(result.response, 80),
            style="green" if result.correct else "red",
        )
    console.print(table)
    for i, result in enumerate(results, start=1):
        render_generation(console, result, title=f"Generation {i}/{len(results)}")


def render_prompt_mode(console: Console, mode: PromptMode) -> None:
    console.print(Panel(mode.system_prompt, title=f"System Prompt: {mode.name}", border_style="magenta"))


def render_rendered_prompt(
    console: Console,
    engine: PromptSwapEngine,
    row: MCQExample,
    mode: PromptMode,
) -> None:
    rendered = engine.render_prompt(row, mode)
    tokens = engine.token_count(rendered)
    title = f"Rendered Prompt: {mode.name}"
    if tokens is not None:
        title += f" ({tokens} tokens)"
    console.print(Panel(Text(rendered, overflow="fold"), title=title, border_style="magenta"))


def render_batch_summary(console: Console, title: str, results: list[GenerationResult]) -> None:
    if not results:
        console.print("[red]No results.[/red]")
        return
    n = len(results)
    pred_counts = Counter(r.pred or "NA" for r in results)
    finish_counts = Counter(r.finish_reason or "NA" for r in results)
    avg_chars = sum(r.response_chars for r in results) / n
    table = Table(title=title, box=box.SQUARE)
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_row("n", str(n))
    table.add_row("accuracy", f"{sum(r.correct for r in results) / n:.3f}")
    table.add_row("answer tag rate", f"{sum(r.has_answer_tag for r in results) / n:.3f}")
    table.add_row("strict answer-only rate", f"{sum(r.strict_answer_only for r in results) / n:.3f}")
    table.add_row("reasoning tag rate", f"{sum(r.has_reasoning_tag for r in results) / n:.3f}")
    table.add_row("think tag rate", f"{sum(r.has_think_tag for r in results) / n:.3f}")
    table.add_row("avg response chars", f"{avg_chars:.1f}")
    table.add_row("pred distribution", " ".join(f"{k}:{v}" for k, v in sorted(pred_counts.items())))
    table.add_row("finish reasons", " ".join(f"{k}:{v}" for k, v in sorted(finish_counts.items())))
    console.print(table)


def render_mode_comparison(console: Console, grouped: dict[str, list[GenerationResult]]) -> None:
    table = Table(title="Prompt Mode Comparison", box=box.SQUARE)
    table.add_column("mode")
    table.add_column("n", justify="right")
    table.add_column("acc", justify="right")
    table.add_column("strict", justify="right")
    table.add_column("reason", justify="right")
    table.add_column("think", justify="right")
    table.add_column("avg chars", justify="right")
    table.add_column("preds")
    for name, results in grouped.items():
        n = len(results)
        preds = Counter(r.pred or "NA" for r in results)
        table.add_row(
            name,
            str(n),
            f"{sum(r.correct for r in results) / n:.3f}" if n else "NA",
            f"{sum(r.strict_answer_only for r in results) / n:.3f}" if n else "NA",
            f"{sum(r.has_reasoning_tag for r in results) / n:.3f}" if n else "NA",
            f"{sum(r.has_think_tag for r in results) / n:.3f}" if n else "NA",
            f"{sum(r.response_chars for r in results) / n:.1f}" if n else "NA",
            " ".join(f"{k}:{v}" for k, v in sorted(preds.items())),
        )
    console.print(table)


def pred_key(result: GenerationResult) -> str:
    return result.pred if result.pred in {"A", "B", "C", "D", "IDK"} else "NA"


def render_pairwise_agreement(
    console: Console,
    modes: list[PromptMode],
    grouped: dict[str, list[GenerationResult]],
) -> None:
    table = Table(title="Pairwise Choice Agreement", box=box.SQUARE)
    table.add_column("mode")
    for mode in modes:
        table.add_column(mode.name, justify="right")

    for left in modes:
        left_results = grouped[left.name]
        row = [left.name]
        for right in modes:
            if left.name == right.name:
                row.append("-")
                continue
            right_results = grouped[right.name]
            n = min(len(left_results), len(right_results))
            same = sum(pred_key(left_results[i]) == pred_key(right_results[i]) for i in range(n))
            row.append(f"{same}/{n} ({same / max(n, 1):.3f})")
        table.add_row(*row)
    console.print(table)


def render_collision_matrix(
    console: Console,
    left_name: str,
    left_results: list[GenerationResult],
    right_name: str,
    right_results: list[GenerationResult],
) -> None:
    n = min(len(left_results), len(right_results))
    present = {pred_key(result) for result in left_results[:n] + right_results[:n]}
    labels = ["A", "B", "C", "D"] + [label for label in ["IDK", "NA"] if label in present]
    counts = {(left, right): 0 for left in labels for right in labels}
    for i in range(n):
        counts[(pred_key(left_results[i]), pred_key(right_results[i]))] += 1

    table = Table(title=f"Choice Collision: {left_name} vs {right_name}", box=box.SQUARE)
    table.add_column(f"{left_name} \\ {right_name}")
    for label in labels:
        table.add_column(label, justify="right")
    table.add_column("row total", justify="right")

    col_totals = Counter()
    for left_label in labels:
        row_total = 0
        cells = [left_label]
        for right_label in labels:
            value = counts[(left_label, right_label)]
            row_total += value
            col_totals[right_label] += value
            cells.append(str(value))
        cells.append(str(row_total))
        table.add_row(*cells)

    total_row = ["col total"] + [str(col_totals[label]) for label in labels] + [str(n)]
    table.add_row(*total_row, style="bold")
    console.print(table)


def render_disagreement_examples(
    console: Console,
    modes: list[PromptMode],
    grouped: dict[str, list[GenerationResult]],
    limit: int = 12,
) -> None:
    n = min(len(grouped[mode.name]) for mode in modes)
    disagreements: list[int] = []
    for i in range(n):
        preds = {pred_key(grouped[mode.name][i]) for mode in modes}
        if len(preds) > 1:
            disagreements.append(i)
    if not disagreements:
        console.print("[green]All sampled rows had identical parsed choices across prompt modes.[/green]")
        return

    table = Table(title=f"First {min(limit, len(disagreements))} Prompt Disagreements", box=box.SQUARE)
    table.add_column("row", justify="right")
    table.add_column("idx")
    table.add_column("gold", justify="center")
    for mode in modes:
        table.add_column(mode.name, justify="center")
    table.add_column("question")

    for i in disagreements[:limit]:
        exemplar = grouped[modes[0].name][i].row
        table.add_row(
            str(exemplar.row_i),
            str(exemplar.idx),
            exemplar.answer,
            *[pred_key(grouped[mode.name][i]) for mode in modes],
            short(exemplar.prompt, 90),
        )
    console.print(table)


def render_collision_report(
    console: Console,
    ckpt: CheckpointSpec,
    modes: list[PromptMode],
    grouped: dict[str, list[GenerationResult]],
) -> None:
    render_mode_comparison(console, grouped)
    render_pairwise_agreement(console, modes, grouped)

    n = min(len(grouped[mode.name]) for mode in modes)
    triple_same = sum(len({pred_key(grouped[mode.name][i]) for mode in modes}) == 1 for i in range(n))
    all_correct = sum(all(grouped[mode.name][i].correct for mode in modes) for i in range(n))
    console.print(
        Panel(
            f"checkpoint={ckpt.name}\n"
            f"matched rows={n}\n"
            f"all three parsed choices identical: {triple_same}/{n} ({triple_same / max(n, 1):.3f})\n"
            f"all three correct: {all_correct}/{n} ({all_correct / max(n, 1):.3f})",
            title="Triple-Match Summary",
            border_style="cyan",
        )
    )

    for left, right in combinations(modes, 2):
        render_collision_matrix(
            console,
            left.name,
            grouped[left.name],
            right.name,
            grouped[right.name],
        )
    render_disagreement_examples(console, modes, grouped)


def list_choices(console: Console, title: str, items: list[Any], active: int) -> None:
    table = Table(title=title, box=box.SQUARE)
    table.add_column("i", justify="right")
    table.add_column("name")
    table.add_column("details")
    for i, item in enumerate(items):
        style = "bold cyan" if i == active else None
        details = getattr(item, "description", None) or getattr(item, "display", None) or getattr(item, "raw", "")
        table.add_row(str(i), item.name, str(details), style=style)
    console.print(table)


def parse_count(parts: list[str], default: int = 1) -> int:
    if len(parts) < 2:
        return default
    return max(1, int(parts[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--checkpoint",
        action="append",
        type=parse_named,
        required=True,
        help=(
            "Checkpoint as NAME=PATH. PATH may be base, a run dir, a global_step_N dir, "
            "a lora_archive/global_step_N adapter, or a full model dir."
        ),
    )
    ap.add_argument("--dataset", default="chemistry")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--dataset-path", type=Path, help="Explicit JSONL path; overrides --dataset/--split.")
    ap.add_argument("--data-root", type=Path, default=PROJECT_ROOT)
    ap.add_argument("--base-model", default="Qwen/Qwen3-8B")
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("/home/mila/a/aghajohm/scratch/answeronly_prompt_probe_cache"),
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/home/mila/a/aghajohm/scratch/answeronly_prompt_probe_outputs"),
    )
    ap.add_argument("--no-log", action="store_true", help="Do not append generated samples to JSONL.")
    ap.add_argument("--sft-lora-alpha", type=int, default=64)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--tensor-parallel-size", type=int, default=0)
    ap.add_argument("--max-lora-rank", type=int, default=64)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Pass enable_thinking=True to Qwen chat template. Default keeps Qwen3 thinking disabled.",
    )
    args = ap.parse_args()

    console = Console()
    data_path = resolve_dataset_path(args)
    dataset_name = args.dataset_path.stem if args.dataset_path else f"{args.dataset}-{args.split}"
    dataset = load_dataset(dataset_name, data_path)
    checkpoints = [
        resolve_checkpoint(name, path, args.base_model, args.cache_dir, args.sft_lora_alpha)
        for name, path in args.checkpoint
    ]
    modes = make_prompt_modes()
    output_path = None
    if not args.no_log:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = args.output_dir.expanduser().resolve() / f"answeronly_prompt_probe_{stamp}.jsonl"
    engine = PromptSwapEngine(
        checkpoints=checkpoints,
        base_model=args.base_model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        tensor_parallel_size=args.tensor_parallel_size,
        max_lora_rank=args.max_lora_rank,
        batch_size=args.batch_size,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        enable_thinking=args.enable_thinking,
        output_path=output_path,
    )

    rng = random.Random(args.seed)
    row_i = 0
    ckpt_i = 0
    mode_i = 0
    last_results: list[GenerationResult] = []

    while True:
        row = dataset.rows[row_i]
        ckpt = checkpoints[ckpt_i]
        mode = modes[mode_i]
        render_header(console, dataset, checkpoints, modes, ckpt_i, mode_i, row_i, engine)
        render_example(console, row)
        if last_results and all(result.row.row_i == row.row_i and result.checkpoint == ckpt.name for result in last_results):
            render_generations(console, last_results)
        console.print(
            Text(
                "n/p/r  g <i>  c [i]  m [i]  sp  rp  gen [N]  cmp [N]  b <N>  ba <N>  cm [N]  h  q",
                style="dim",
            )
        )
        if output_path is not None:
            console.print(Text(f"log: {output_path}", style="dim"))
        try:
            cmd = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if cmd in {"q", "quit", "exit"}:
            break
        if cmd in {"h", "help", "?"}:
            console.print("[bold]commands[/bold]")
            console.print(
                Text(
                    "  n / p       next / previous row\n"
                    "  r           random row\n"
                    "  g <i>       goto row index\n"
                    "  c           list checkpoints\n"
                    "  c <i>       switch checkpoint\n"
                    "  m           list prompt modes\n"
                    "  m <i>       switch prompt mode\n"
                    "  sp          show active system prompt\n"
                    "  rp          show active rendered chat prompt\n"
                    "  gen [N]     generate active row N times with active prompt mode\n"
                    "  cmp [N]     generate active row N times under all prompt modes\n"
                    "  b <N>       sample N random rows with active prompt mode\n"
                    "  ba <N>      sample N random rows under all prompt modes\n"
                    "  collide [N] sample N matched rows and show choice collision matrices; default 100\n"
                    "  cm [N]      alias for collide\n"
                    "  temp <x>    update temperature\n"
                    "  top_p <x>   update top_p\n"
                    "  max <N>     update max_tokens\n"
                    "  q           quit"
                )
            )
            input("press Enter to continue... ")
            continue
        if cmd in {"", "n", "next"}:
            row_i = min(row_i + 1, len(dataset.rows) - 1)
            last_results = []
            continue
        if cmd in {"p", "prev"}:
            row_i = max(row_i - 1, 0)
            last_results = []
            continue
        if cmd in {"r", "rand", "random"}:
            row_i = rng.randrange(len(dataset.rows))
            last_results = []
            continue
        if cmd.startswith("g "):
            try:
                row_i = max(0, min(int(cmd.split()[1]), len(dataset.rows) - 1))
                last_results = []
            except (ValueError, IndexError):
                console.print("[red]usage: g <index>[/red]")
                input("press Enter to continue... ")
            continue
        if cmd == "c":
            list_choices(console, "Checkpoints", checkpoints, ckpt_i)
            input("press Enter to continue... ")
            continue
        if cmd.startswith("c "):
            try:
                ckpt_i = max(0, min(int(cmd.split()[1]), len(checkpoints) - 1))
                last_results = []
            except (ValueError, IndexError):
                console.print("[red]usage: c <index>[/red]")
                input("press Enter to continue... ")
            continue
        if cmd == "m":
            list_choices(console, "Prompt Modes", modes, mode_i)
            input("press Enter to continue... ")
            continue
        if cmd.startswith("m "):
            try:
                mode_i = max(0, min(int(cmd.split()[1]), len(modes) - 1))
                last_results = []
            except (ValueError, IndexError):
                console.print("[red]usage: m <index>[/red]")
                input("press Enter to continue... ")
            continue
        if cmd == "sp":
            render_prompt_mode(console, mode)
            input("press Enter to continue... ")
            continue
        if cmd == "rp":
            render_rendered_prompt(console, engine, row, mode)
            input("press Enter to continue... ")
            continue
        if cmd == "gen" or cmd.startswith("gen "):
            try:
                n_gen = parse_count(cmd.split(), default=1)
            except ValueError:
                console.print("[red]usage: gen [N][/red]")
                input("press Enter to continue... ")
                continue
            if n_gen > 1 and engine.temperature <= 0.0:
                console.print("[dim]temperature is 0.0, so repeated samples are expected to be similar[/dim]")
            console.print(f"[cyan]generating {n_gen} sample(s) with {ckpt.name} / {mode.name}[/cyan]")
            last_results = engine.generate_samples(ckpt, mode, row, n_gen, console=console)
            continue
        if cmd == "cmp" or cmd.startswith("cmp "):
            try:
                n_gen = parse_count(cmd.split(), default=1)
            except ValueError:
                console.print("[red]usage: cmp [N][/red]")
                input("press Enter to continue... ")
                continue
            all_results: list[GenerationResult] = []
            for prompt_mode in modes:
                console.print(f"[cyan]generating {n_gen} sample(s) with {ckpt.name} / {prompt_mode.name}[/cyan]")
                all_results.extend(engine.generate_samples(ckpt, prompt_mode, row, n_gen, console=console))
            last_results = all_results
            continue
        if cmd.startswith("b "):
            try:
                n = int(cmd.split()[1])
            except (ValueError, IndexError):
                console.print("[red]usage: b <N>[/red]")
                input("press Enter to continue... ")
                continue
            n = max(1, min(n, len(dataset.rows)))
            sampled = rng.sample(dataset.rows, n)
            console.print(f"[cyan]evaluating {n} sampled rows with {ckpt.name} / {mode.name}[/cyan]")
            results = engine.generate_many(ckpt, mode, sampled, console=console)
            render_batch_summary(console, f"Batch Summary: {ckpt.name} / {mode.name}", results)
            input("press Enter to continue... ")
            continue
        if cmd.startswith("ba "):
            try:
                n = int(cmd.split()[1])
            except (ValueError, IndexError):
                console.print("[red]usage: ba <N>[/red]")
                input("press Enter to continue... ")
                continue
            n = max(1, min(n, len(dataset.rows)))
            sampled = rng.sample(dataset.rows, n)
            grouped: dict[str, list[GenerationResult]] = {}
            for prompt_mode in modes:
                console.print(f"[cyan]evaluating {n} sampled rows with {ckpt.name} / {prompt_mode.name}[/cyan]")
                grouped[prompt_mode.name] = engine.generate_many(ckpt, prompt_mode, sampled, console=console)
            render_mode_comparison(console, grouped)
            input("press Enter to continue... ")
            continue
        if cmd == "collide" or cmd.startswith("collide ") or cmd == "cm" or cmd.startswith("cm "):
            try:
                n = parse_count(cmd.split(), default=100)
            except ValueError:
                console.print("[red]usage: collide [N][/red]")
                input("press Enter to continue... ")
                continue
            n = max(1, min(n, len(dataset.rows)))
            sampled = rng.sample(dataset.rows, n)
            grouped: dict[str, list[GenerationResult]] = {}
            total_generations = n * len(modes)
            console.print(
                f"[cyan]evaluating {n} matched rows across {len(modes)} prompt modes "
                f"({total_generations} total generations) with checkpoint {ckpt.name}[/cyan]"
            )
            for prompt_mode in modes:
                console.print(f"[cyan]running {prompt_mode.name}...[/cyan]")
                grouped[prompt_mode.name] = engine.generate_many(ckpt, prompt_mode, sampled, console=console)
            render_collision_report(console, ckpt, modes, grouped)
            input("press Enter to continue... ")
            continue
        if cmd.startswith("temp "):
            try:
                engine.temperature = float(cmd.split()[1])
            except (ValueError, IndexError):
                console.print("[red]usage: temp <float>[/red]")
                input("press Enter to continue... ")
            continue
        if cmd.startswith("top_p "):
            try:
                engine.top_p = float(cmd.split()[1])
            except (ValueError, IndexError):
                console.print("[red]usage: top_p <float>[/red]")
                input("press Enter to continue... ")
            continue
        if cmd.startswith("max "):
            try:
                engine.max_tokens = max(1, int(cmd.split()[1]))
            except (ValueError, IndexError):
                console.print("[red]usage: max <int>[/red]")
                input("press Enter to continue... ")
            continue
        console.print(f"[red]unknown command: {cmd!r}[/red]")
        input("press Enter to continue... ")


if __name__ == "__main__":
    main()
