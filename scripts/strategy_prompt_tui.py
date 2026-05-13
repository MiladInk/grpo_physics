#!/usr/bin/env python3
"""Rich TUI for probing MCQ prompting strategies with vLLM.

Examples:
    python scripts/strategy_prompt_tui.py \
        --checkpoint base=base \
        --dataset chemistry --split test

    python scripts/strategy_prompt_tui.py \
        --checkpoint step500=/path/to/global_step_500 \
        --dataset-path ourdatasets/sciknoweval/chemistry/test.json

Commands in the UI:
    n / p          next / previous row
    g <i>          goto row index
    c / c <i>      list / switch checkpoint
    s / s <i>      list / switch prompting strategy
    gen [N]        generate active row N times with active prompt strategy
    b <N>          sample N rows and evaluate active prompt strategy
    ba <N>         sample N rows and evaluate all prompt strategies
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


DEFAULT_SYSTEM_PROMPT = (
    "\nGiven a question and four options, please select the right answer. "
    "Respond in the following format:\n<reasoning>\n...\n</reasoning>\n<answer>\n...\n</answer>\n\n"
    "For the answer, only output the letter corresponding to the correct option (A, B, C, or D), "
    "and nothing else. Do not restate the answer text. For example, if the answer is \"A\", just output:\n"
    "<answer>\nA\n</answer>\n"
)

STRATEGY_EXECUTE_SYSTEM_PROMPT = (
    "\nGiven a question and four options, please select the right answer. "
    "First write a plan for how to solve the question inside <strategy> and </strategy> tags. "
    "Then execute that plan inside <execute> and </execute> tags. "
    "Finally provide the selected option inside <answer> and </answer> tags.\n\n"
    "Respond in the following format:\n"
    "<strategy>\n...\n</strategy>\n"
    "<execute>\n...\n</execute>\n"
    "<answer>\n...\n</answer>\n\n"
    "For the answer, only output the letter corresponding to the correct option (A, B, C, or D), "
    "and nothing else. Do not restate the answer text. For example, if the answer is \"A\", just output:\n"
    "<answer>\nA\n</answer>\n"
)

META_STRATEGY_EXECUTE_SYSTEM_PROMPT = (
    "\nGiven a question and four options, please select the right answer. "
    "First write a meta-level approach for how to solve this kind of question inside "
    "<strategy> and </strategy> tags. The strategy should describe the method only; "
    "do not solve the specific question or include detailed question-specific reasoning there. "
    "Then execute that strategy in detail inside <execute> and </execute> tags. "
    "Finally provide the selected option inside <answer> and </answer> tags.\n\n"
    "Respond in the following format:\n"
    "<strategy>\n...\n</strategy>\n"
    "<execute>\n...\n</execute>\n"
    "<answer>\n...\n</answer>\n\n"
    "For the answer, only output the letter corresponding to the correct option (A, B, C, or D), "
    "and nothing else. Do not restate the answer text. For example, if the answer is \"A\", just output:\n"
    "<answer>\nA\n</answer>\n"
)

ANSWER_RE = re.compile(r"<answer>\s*(IDK|[A-Z])\s*</answer>", re.IGNORECASE | re.DOTALL)
FALLBACK_ANSWER_RE = re.compile(r"\b(IDK|[A-D])\b", re.IGNORECASE)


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
    adapter_path: str | None = None
    display: str = ""


@dataclass
class PromptStrategy:
    name: str
    description: str
    system_prompt: str


@dataclass
class GenerationResult:
    row: MCQExample
    checkpoint: str
    strategy: str
    response: str
    pred: str | None
    correct: bool
    has_answer_tag: bool
    has_strategy_tag: bool
    has_execute_tag: bool
    finish_reason: str | None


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
                answer=answer.strip(),
                system=item.get("system") if isinstance(item.get("system"), str) else None,
                raw=item,
            )
        )
    if not rows:
        raise SystemExit(f"No usable MCQ rows with prompt/answer fields in {path}")
    return MCQDataset(name=name, path=path, rows=rows)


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
        assets = get_eval_assets(path, kind, cache_root / name, base_model, sft_lora_alpha)
        return CheckpointSpec(
            name=name,
            raw=str(path),
            model_for_vllm=base_model,
            tokenizer_path=assets["tokenizer_path"],
            adapter_path=assets["adapter_path"],
            display=f"{base_model} + {assets['adapter_path']}",
        )

    if (path / "adapter_config.json").exists():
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


def extract_answer_letter(text: str) -> tuple[str | None, bool]:
    match = ANSWER_RE.search(text)
    if match:
        return match.group(1).upper(), True
    fallback = FALLBACK_ANSWER_RE.search(text)
    return (fallback.group(1).upper(), False) if fallback else (None, False)


def has_tag_pair(text: str, tag: str) -> bool:
    return re.search(rf"<{tag}>\s*.+?\s*</{tag}>", text, re.IGNORECASE | re.DOTALL) is not None


def short(text: str, limit: int) -> str:
    text = text.replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 3] + "..."


class PromptProbeEngine:
    def __init__(
        self,
        checkpoints: list[CheckpointSpec],
        base_model: str,
        max_model_len: int,
        gpu_memory_utilization: float,
        dtype: str,
        tensor_parallel_size: int,
        batch_size: int,
        temperature: float,
        top_p: float,
        max_tokens: int,
        enable_thinking: bool,
    ):
        self.checkpoints = checkpoints
        self.base_model = base_model
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.dtype = dtype
        self.tensor_parallel_size = tensor_parallel_size
        self.batch_size = batch_size
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self._llm = None
        self._tokenizer = None
        self._sampling_params = None
        self._lora_requests: dict[str, Any] = {}

    def load(self) -> None:
        if self._llm is not None:
            return
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        any_lora = any(c.adapter_path for c in self.checkpoints)
        model_path = self.base_model
        tokenizer_path = self.base_model
        if not any_lora and len(self.checkpoints) == 1:
            model_path = self.checkpoints[0].model_for_vllm
            tokenizer_path = self.checkpoints[0].tokenizer_path
        self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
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
            llm_kwargs["max_lora_rank"] = 64
        if self.tensor_parallel_size > 0:
            llm_kwargs["tensor_parallel_size"] = self.tensor_parallel_size
        self._llm = LLM(**llm_kwargs)
        self._sampling_params = SamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
        )
        lora_id = 1
        for ckpt in self.checkpoints:
            if ckpt.adapter_path:
                self._lora_requests[ckpt.name] = LoRARequest(ckpt.name, lora_id, ckpt.adapter_path)
                lora_id += 1

    def render_prompt(self, row: MCQExample, strategy: PromptStrategy) -> str:
        self.load()
        assert self._tokenizer is not None
        messages = [
            {"role": "system", "content": strategy.system_prompt},
            {"role": "user", "content": row.prompt},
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

    def generate_many(
        self,
        ckpt: CheckpointSpec,
        strategy: PromptStrategy,
        rows: list[MCQExample],
        console: Console | None = None,
    ) -> list[GenerationResult]:
        self.load()
        assert self._llm is not None
        assert self._sampling_params is not None

        results: list[GenerationResult] = []
        for offset in range(0, len(rows), self.batch_size):
            chunk = rows[offset: offset + self.batch_size]
            prompts = [self.render_prompt(row, strategy) for row in chunk]
            outs = self._llm.generate(
                prompts,
                self._sampling_params,
                use_tqdm=False,
                lora_request=self._lora_requests.get(ckpt.name),
            )
            for row, out in zip(chunk, outs):
                completion = out.outputs[0]
                response = completion.text
                pred, has_answer = extract_answer_letter(response)
                results.append(
                    GenerationResult(
                        row=row,
                        checkpoint=ckpt.name,
                        strategy=strategy.name,
                        response=response,
                        pred=pred,
                        correct=pred == row.answer.upper(),
                        has_answer_tag=has_answer,
                        has_strategy_tag=has_tag_pair(response, "strategy"),
                        has_execute_tag=has_tag_pair(response, "execute"),
                        finish_reason=getattr(completion, "finish_reason", None),
                    )
                )
            if console is not None and len(rows) > self.batch_size:
                console.print(f"[dim]generated {min(offset + len(chunk), len(rows))}/{len(rows)} rows[/dim]")
        return results

    def generate_samples(
        self,
        ckpt: CheckpointSpec,
        strategy: PromptStrategy,
        row: MCQExample,
        n: int,
        console: Console | None = None,
    ) -> list[GenerationResult]:
        return self.generate_many(ckpt, strategy, [row] * n, console=console)

    def generate_one(self, ckpt: CheckpointSpec, strategy: PromptStrategy, row: MCQExample) -> GenerationResult:
        return self.generate_samples(ckpt, strategy, row, 1)[0]


def render_header(
    console: Console,
    dataset: MCQDataset,
    checkpoints: list[CheckpointSpec],
    strategies: list[PromptStrategy],
    ckpt_i: int,
    strat_i: int,
    row_i: int,
) -> None:
    console.clear()
    ckpt = checkpoints[ckpt_i]
    strat = strategies[strat_i]
    body = (
        f"checkpoint [{ckpt_i}] {ckpt.name}\n"
        f"strategy   [{strat_i}] {strat.name}: {strat.description}\n"
        f"dataset    {dataset.name} ({len(dataset.rows)} rows)\n"
        f"row        {row_i + 1}/{len(dataset.rows)}"
    )
    console.print(Panel(body, title="Strategy Prompt Probe", border_style="cyan"))


def render_example(console: Console, row: MCQExample) -> None:
    meta = f"idx={row.idx}  answer={row.answer!r}"
    console.print(Panel(meta, title="Row", border_style="blue"))
    console.print(Panel(Text(row.prompt, overflow="fold"), title="Prompt", border_style="blue"))


def render_generation(console: Console, result: GenerationResult, title: str = "Generation Result") -> None:
    style = "green" if result.correct else "red"
    tag_bits = [
        f"answer_tag={'yes' if result.has_answer_tag else 'no'}",
        f"strategy_tag={'yes' if result.has_strategy_tag else 'no'}",
        f"execute_tag={'yes' if result.has_execute_tag else 'no'}",
    ]
    meta = (
        f"ckpt={result.checkpoint}  strategy={result.strategy}  "
        f"gold={result.row.answer}  pred={result.pred or 'NA'}  "
        f"correct={result.correct}  finish={result.finish_reason or 'NA'}\n"
        + "  ".join(tag_bits)
    )
    console.print(Panel(meta, title=title, border_style=style))
    console.print(Panel(Text(result.response, overflow="fold"), title="Response", border_style=style))


def render_generations(console: Console, results: list[GenerationResult]) -> None:
    for i, result in enumerate(results, start=1):
        render_generation(console, result, title=f"Generation Result {i}/{len(results)}")


def render_strategy_prompt(console: Console, strategy: PromptStrategy) -> None:
    console.print(Panel(strategy.system_prompt, title=f"System Prompt: {strategy.name}", border_style="magenta"))


def render_batch_summary(console: Console, title: str, results: list[GenerationResult]) -> None:
    if not results:
        console.print("[red]No results.[/red]")
        return
    pred_counts = Counter(r.pred or "NA" for r in results)
    n = len(results)
    acc = sum(r.correct for r in results) / n
    answer_tag = sum(r.has_answer_tag for r in results) / n
    strategy_tag = sum(r.has_strategy_tag for r in results) / n
    execute_tag = sum(r.has_execute_tag for r in results) / n
    table = Table(title=title, box=box.SQUARE)
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_row("n", str(n))
    table.add_row("accuracy", f"{acc:.3f}")
    table.add_row("answer tag rate", f"{answer_tag:.3f}")
    table.add_row("strategy tag rate", f"{strategy_tag:.3f}")
    table.add_row("execute tag rate", f"{execute_tag:.3f}")
    table.add_row("pred distribution", " ".join(f"{k}:{v}" for k, v in sorted(pred_counts.items())))
    console.print(table)


def render_comparison(console: Console, grouped: dict[str, list[GenerationResult]]) -> None:
    table = Table(title="Prompt Strategy Comparison", box=box.SQUARE)
    table.add_column("strategy")
    table.add_column("n", justify="right")
    table.add_column("acc", justify="right")
    table.add_column("answer tag", justify="right")
    table.add_column("strategy tag", justify="right")
    table.add_column("execute tag", justify="right")
    table.add_column("preds")
    for name, results in grouped.items():
        n = len(results)
        preds = Counter(r.pred or "NA" for r in results)
        table.add_row(
            name,
            str(n),
            f"{sum(r.correct for r in results) / n:.3f}" if n else "NA",
            f"{sum(r.has_answer_tag for r in results) / n:.3f}" if n else "NA",
            f"{sum(r.has_strategy_tag for r in results) / n:.3f}" if n else "NA",
            f"{sum(r.has_execute_tag for r in results) / n:.3f}" if n else "NA",
            " ".join(f"{k}:{v}" for k, v in sorted(preds.items())),
        )
    console.print(table)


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


def make_strategies() -> list[PromptStrategy]:
    return [
        PromptStrategy(
            name="default",
            description="repo-standard <reasoning> then <answer> prompt",
            system_prompt=DEFAULT_SYSTEM_PROMPT,
        ),
        PromptStrategy(
            name="strategy_execute",
            description="force <strategy>, then <execute>, then <answer>",
            system_prompt=STRATEGY_EXECUTE_SYSTEM_PROMPT,
        ),
        PromptStrategy(
            name="meta_strategy_execute",
            description="meta-level <strategy>, detailed <execute>, then <answer>",
            system_prompt=META_STRATEGY_EXECUTE_SYSTEM_PROMPT,
        ),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", action="append", type=parse_named, required=True,
                    help="Checkpoint as NAME=PATH. Use NAME=base for the base model.")
    ap.add_argument("--dataset", default="chemistry",
                    help="Dataset dir under ourdatasets/sciknoweval/ when --dataset-path is omitted.")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--dataset-path", type=Path,
                    help="Explicit JSONL dataset path. Overrides --dataset/--split.")
    ap.add_argument("--data-root", type=Path, default=PROJECT_ROOT)
    ap.add_argument("--base-model", default="Qwen/Qwen3-8B")
    ap.add_argument("--cache-dir", type=Path,
                    default=Path("/home/mila/a/aghajohm/scratch/strategy_prompt_tui_cache"))
    ap.add_argument("--sft-lora-alpha", type=int, default=64)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--tensor-parallel-size", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--enable-thinking", action="store_true",
                    help="Pass enable_thinking=True to Qwen chat template.")
    args = ap.parse_args()

    console = Console()
    data_path = resolve_dataset_path(args)
    dataset_name = args.dataset_path.stem if args.dataset_path else f"{args.dataset}-{args.split}"
    dataset = load_dataset(dataset_name, data_path)
    checkpoints = [
        resolve_checkpoint(name, path, args.base_model, args.cache_dir, args.sft_lora_alpha)
        for name, path in args.checkpoint
    ]
    strategies = make_strategies()
    engine = PromptProbeEngine(
        checkpoints=checkpoints,
        base_model=args.base_model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        tensor_parallel_size=args.tensor_parallel_size,
        batch_size=args.batch_size,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        enable_thinking=args.enable_thinking,
    )
    rng = random.Random(args.seed)
    row_i = 0
    ckpt_i = 0
    strat_i = 0
    last_results: list[GenerationResult] = []

    while True:
        row = dataset.rows[row_i]
        ckpt = checkpoints[ckpt_i]
        strategy = strategies[strat_i]
        render_header(console, dataset, checkpoints, strategies, ckpt_i, strat_i, row_i)
        render_example(console, row)
        if last_results and all(
            result.row.row_i == row.row_i and result.checkpoint == ckpt.name and result.strategy == strategy.name
            for result in last_results
        ):
            render_generations(console, last_results)
        console.print(Text("n/p  g <i>  c [i]  s [i]  sp  gen [N]  b <N>  ba <N>  h  q", style="dim"))
        try:
            cmd = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if cmd in {"q", "quit", "exit"}:
            break
        if cmd in {"h", "help", "?"}:
            console.print("[bold]commands[/bold]")
            console.print(Text(
                "  n / p       next / previous dataset row\n"
                "  g <i>       goto row index\n"
                "  c           list checkpoints\n"
                "  c <i>       switch checkpoint\n"
                "  s           list prompt strategies\n"
                "  s <i>       switch prompt strategy\n"
                "  sp          show active system prompt\n"
                "  gen [N]     generate active row N times with active strategy\n"
                "  b <N>       sample N rows and evaluate active strategy\n"
                "  ba <N>      sample N rows once and evaluate all strategies\n"
                "  q           quit"
            ))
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
        if cmd == "s":
            list_choices(console, "Prompt Strategies", strategies, strat_i)
            input("press Enter to continue... ")
            continue
        if cmd.startswith("s "):
            try:
                strat_i = max(0, min(int(cmd.split()[1]), len(strategies) - 1))
                last_results = []
            except (ValueError, IndexError):
                console.print("[red]usage: s <index>[/red]")
                input("press Enter to continue... ")
            continue
        if cmd == "sp":
            render_strategy_prompt(console, strategy)
            input("press Enter to continue... ")
            continue
        if cmd == "gen" or cmd.startswith("gen "):
            parts = cmd.split()
            try:
                n_gen = int(parts[1]) if len(parts) > 1 else 1
            except (ValueError, IndexError):
                console.print("[red]usage: gen [N][/red]")
                input("press Enter to continue... ")
                continue
            n_gen = max(1, n_gen)
            console.print(
                f"[cyan]generating {n_gen} sample(s) for row {row.idx} "
                f"with checkpoint {ckpt.name}, strategy {strategy.name}...[/cyan]"
            )
            if n_gen > 1 and engine.temperature <= 0.0:
                console.print("[dim]temperature is 0.0, so repeated samples are expected to be very similar[/dim]")
            last_results = engine.generate_samples(ckpt, strategy, row, n_gen, console=console)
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
            console.print(f"[cyan]evaluating {n} sampled rows with strategy {strategy.name}...[/cyan]")
            results = engine.generate_many(ckpt, strategy, sampled, console=console)
            render_batch_summary(console, f"Batch Summary: {ckpt.name} / {strategy.name}", results)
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
            for strat in strategies:
                console.print(f"[cyan]evaluating {n} sampled rows with strategy {strat.name}...[/cyan]")
                grouped[strat.name] = engine.generate_many(ckpt, strat, sampled, console=console)
            render_comparison(console, grouped)
            input("press Enter to continue... ")
            continue
        console.print(f"[red]unknown command: {cmd!r}[/red]")
        input("press Enter to continue... ")


if __name__ == "__main__":
    main()
