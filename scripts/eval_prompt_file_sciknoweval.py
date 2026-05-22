#!/usr/bin/env python3
"""Evaluate SciKnowEval with a prompt loaded from a text file.

The prompt file is treated as the system prompt by default, matching the
repo-standard SciKnowEval format where each dataset row already contains the
question, choices, and "Please reason step by step." suffix as the user turn.

If the prompt file contains ``{prompt}``, ``{question}``, ``{choices}``, or
``{idx}``, it is treated as a full per-question template and rendered into one
user message instead. This is useful when a prompt experiment needs to place
the question in a particular scaffold.

Examples:
    python scripts/eval_prompt_file_sciknoweval.py \
        prompts/sciknoweval_current_prompt.txt \
        --dataset chemistry --n-questions 200 --n-samples 4

    python scripts/eval_prompt_file_sciknoweval.py prompt.txt \
        --dataset physics --checkpoint ~/scratch/ttrl_runs/my_run/global_step_100

Commands in the response browser:
    n / <Enter>   next question
    p             previous question
    r             random question
    g <i>         goto displayed subset index, 0-based
    s <i>         show sample i for the current question
    w             next question with no correct sample
    b             previous question with no correct sample
    prompt        show rendered chat prompt for the current question
    help          show commands
    q             quit
"""

from __future__ import annotations

import argparse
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

# vLLM worker subprocesses need spawn on the local cluster.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_PROMPT_FILE = PROJECT_ROOT / "prompts" / "sciknoweval_current_prompt.txt"
DEFAULT_OUTPUT_DIR = Path("/home/mila/a/aghajohm/scratch/prompt_file_eval")
DEFAULT_CACHE_DIR = Path("/home/mila/a/aghajohm/scratch/prompt_file_eval_cache")

ANSWER_RE = re.compile(r"<answer>\s*(IDK|[A-D])\s*</answer>", re.IGNORECASE | re.DOTALL)
FALLBACK_ANSWER_RE = re.compile(r"\b(IDK|[A-D])\b", re.IGNORECASE)
STRICT_ANSWER_ONLY_RE = re.compile(
    r"^\s*<answer>\s*(IDK|[A-D])\s*</answer>\s*$",
    re.IGNORECASE | re.DOTALL,
)
CHOICE_LINE_RE = re.compile(r"^([A-D]):\s*(.+)$", re.MULTILINE)


DEFAULT_SYSTEM_PROMPT = """
Given a question and four options, please select the right answer. Respond in the following format:
<reasoning>
...
</reasoning>
<answer>
...
</answer>

For the answer, only output the letter corresponding to the correct option (A, B, C, or D), and nothing else. Do not restate the answer text. For example, if the answer is "A", just output:
<answer>
A
</answer>
""".lstrip("\n").rstrip()


@dataclass(frozen=True)
class MCQExample:
    subset_i: int
    row_i: int
    idx: Any
    prompt: str
    answer: str
    raw: dict[str, Any]


@dataclass(frozen=True)
class ModelSpec:
    model_for_vllm: str
    tokenizer_path: str
    adapter_path: str | None
    display: str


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
    pred: str | None
    correct: bool
    has_answer_tag: bool
    strict_answer_only: bool
    finish_reason: str | None
    response_chars: int
    response_tokens: int | None


def sanitize_slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "item"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.expanduser().resolve().open() as f:
        return [json.loads(line) for line in f if line.strip()]


def resolve_dataset_path(args: argparse.Namespace) -> Path:
    if args.dataset_path is not None:
        return args.dataset_path.expanduser().resolve()
    return (
        args.data_root.expanduser().resolve()
        / "ourdatasets"
        / "sciknoweval"
        / args.dataset
        / f"{args.split}.json"
    )


def load_examples(path: Path) -> list[MCQExample]:
    rows = []
    for row_i, row in enumerate(load_jsonl(path)):
        prompt = row.get("prompt")
        answer = row.get("answer") or row.get("reward_model", {}).get("ground_truth")
        if not isinstance(prompt, str) or not isinstance(answer, str):
            continue
        rows.append(
            MCQExample(
                subset_i=-1,
                row_i=row_i,
                idx=row.get("idx", row_i),
                prompt=prompt,
                answer=answer.strip().upper(),
                raw=row,
            )
        )
    if not rows:
        raise SystemExit(f"No usable rows with prompt/answer fields in {path}")
    return rows


def choose_subset(rows: list[MCQExample], n: int, mode: str, seed: int) -> list[MCQExample]:
    if n <= 0:
        raise SystemExit("--n-questions must be positive")
    if mode == "first":
        selected = rows[: min(n, len(rows))]
    elif mode == "random":
        rng = random.Random(seed)
        selected = rng.sample(rows, min(n, len(rows)))
    else:
        raise ValueError(f"Unsupported subset mode: {mode!r}")
    return [
        MCQExample(
            subset_i=i,
            row_i=row.row_i,
            idx=row.idx,
            prompt=row.prompt,
            answer=row.answer,
            raw=row.raw,
        )
        for i, row in enumerate(selected)
    ]


def extract_answer_letter(text: str) -> tuple[str | None, bool]:
    match = ANSWER_RE.search(text)
    if match:
        return match.group(1).upper(), True
    fallback = FALLBACK_ANSWER_RE.search(text)
    return (fallback.group(1).upper(), False) if fallback else (None, False)


def has_tag_pair(text: str, tag: str) -> bool:
    return re.search(rf"<{tag}>\s*.+?\s*</{tag}>", text, re.IGNORECASE | re.DOTALL) is not None


def compact(text: str, limit: int = 100) -> str:
    one_line = re.sub(r"\s+", " ", text).strip()
    return one_line if len(one_line) <= limit else one_line[: limit - 3] + "..."


def choices_from_prompt(prompt: str) -> str:
    matches = CHOICE_LINE_RE.findall(prompt)
    return "\n".join(f"{label}: {text}" for label, text in matches)


def question_from_prompt(prompt: str) -> str:
    match = CHOICE_LINE_RE.search(prompt)
    if match is None:
        return prompt.strip()
    return prompt[: match.start()].strip()


def render_template(prompt_text: str, row: MCQExample) -> str:
    rendered = prompt_text
    replacements = {
        "{prompt}": row.prompt,
        "{question}": question_from_prompt(row.prompt),
        "{choices}": choices_from_prompt(row.prompt),
        "{idx}": str(row.idx),
    }
    for key, value in replacements.items():
        rendered = rendered.replace(key, value)
    return rendered


def prompt_uses_row_template(prompt_text: str) -> bool:
    return any(token in prompt_text for token in ("{prompt}", "{question}", "{choices}", "{idx}"))


def render_assistant_prefill(prefill_text: str, system_prompt: str, row: MCQExample) -> str:
    rendered = render_template(prefill_text, row)
    return rendered.replace("{system_prompt}", system_prompt)


def render_thinking_prefill(prefill_text: str, system_prompt: str, row: MCQExample) -> str:
    rendered = render_assistant_prefill(prefill_text, system_prompt, row)
    if re.match(r"\s*<think(?:\s[^>]*)?>", rendered, re.IGNORECASE):
        return rendered
    return "<think>\n" + rendered


def build_messages(prompt_text: str, row: MCQExample, force_template: bool = False) -> list[dict[str, str]]:
    if force_template or prompt_uses_row_template(prompt_text):
        return [{"role": "user", "content": render_template(prompt_text, row)}]
    return [
        {"role": "system", "content": prompt_text},
        {"role": "user", "content": row.prompt},
    ]


def render_chat_prompt(
    tokenizer: Any,
    prompt_text: str,
    row: MCQExample,
    enable_thinking: bool,
    force_template: bool = False,
    assistant_prefill: str | None = None,
) -> str:
    messages = build_messages(prompt_text, row, force_template=force_template)
    effective_enable_thinking = enable_thinking or bool(assistant_prefill)
    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=effective_enable_thinking,
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    if assistant_prefill:
        rendered += render_thinking_prefill(assistant_prefill, prompt_text, row)
    return rendered


def detect_adapter_dir(path: Path) -> bool:
    return (path / "adapter_config.json").exists() and (
        (path / "adapter_model.safetensors").exists()
        or (path / "adapter_model.bin").exists()
    )


def step_num(path: Path) -> int:
    match = re.search(r"global_step_(\d+)$", path.name)
    return int(match.group(1)) if match else -1


def latest_valid_step(run_dir: Path) -> tuple[Path, str] | None:
    from scripts.eval_checkpoint_permuted import detect_checkpoint_kind

    candidates = []
    for step_dir in run_dir.glob("global_step_*"):
        if not step_dir.is_dir():
            continue
        kind = detect_checkpoint_kind(step_dir)
        if kind is not None:
            candidates.append((step_dir, kind))
    return sorted(candidates, key=lambda item: step_num(item[0]))[-1] if candidates else None


def latest_lora_archive_adapter(run_dir: Path) -> Path | None:
    archive = run_dir / "lora_archive"
    if not archive.exists():
        return None
    adapters = [p for p in archive.glob("global_step_*") if p.is_dir() and detect_adapter_dir(p)]
    return sorted(adapters, key=step_num)[-1] if adapters else None


def resolve_model_spec(
    base_model: str,
    checkpoint: str | None,
    cache_dir: Path,
    sft_lora_alpha: int,
) -> ModelSpec:
    if checkpoint is None or checkpoint.lower() in {"base", "none", "baseline"}:
        return ModelSpec(
            model_for_vllm=base_model,
            tokenizer_path=base_model,
            adapter_path=None,
            display=base_model,
        )

    path = Path(checkpoint).expanduser().resolve()
    if not path.exists():
        raise SystemExit(f"--checkpoint does not exist: {path}")

    if detect_adapter_dir(path):
        return ModelSpec(
            model_for_vllm=base_model,
            tokenizer_path=base_model,
            adapter_path=str(path),
            display=f"{base_model} + {path}",
        )

    from scripts.eval_checkpoint_permuted import detect_checkpoint_kind, get_eval_assets

    kind = detect_checkpoint_kind(path) if path.is_dir() else None
    if kind is not None:
        assets = get_eval_assets(path, kind, cache_dir / sanitize_slug(path.name), base_model, sft_lora_alpha)
        return ModelSpec(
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
                cache_dir / sanitize_slug(path.name),
                base_model,
                sft_lora_alpha,
            )
            return ModelSpec(
                model_for_vllm=base_model,
                tokenizer_path=assets["tokenizer_path"],
                adapter_path=assets["adapter_path"],
                display=f"{base_model} + {assets['adapter_path']} (latest from {path.name})",
            )

        archive_adapter = latest_lora_archive_adapter(path)
        if archive_adapter is not None:
            return ModelSpec(
                model_for_vllm=base_model,
                tokenizer_path=base_model,
                adapter_path=str(archive_adapter),
                display=f"{base_model} + {archive_adapter} (latest lora_archive)",
            )

    return ModelSpec(
        model_for_vllm=str(path),
        tokenizer_path=str(path),
        adapter_path=None,
        display=str(path),
    )


def majority_vote(preds: list[str | None]) -> str | None:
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
    majority_preds = [majority_vote([record.pred for record in group]) for group in records_by_question]
    golds = [group[0].gold for group in records_by_question if group]
    question_any_correct = [any(record.correct for record in group) for group in records_by_question]
    response_chars = [record.response_chars for record in flat]
    response_tokens = [record.response_tokens for record in flat if record.response_tokens is not None]
    pred_counts = Counter(record.pred or "NA" for record in flat)
    finish_counts = Counter(record.finish_reason or "NA" for record in flat)

    metrics = {
        "questions": question_total,
        "samples_per_question": n_samples,
        "total_samples": total,
        "sample_accuracy": sum(record.correct for record in flat) / max(total, 1),
        "majority_accuracy": sum(pred == gold for pred, gold in zip(majority_preds, golds)) / max(question_total, 1),
        f"pass_at_{n_samples}": sum(question_any_correct) / max(question_total, 1),
        "parse_rate": sum(record.pred is not None for record in flat) / max(total, 1),
        "answer_tag_rate": sum(record.has_answer_tag for record in flat) / max(total, 1),
        "strict_answer_only_rate": sum(record.strict_answer_only for record in flat) / max(total, 1),
        "reasoning_tag_rate": sum(has_tag_pair(record.output, "reasoning") for record in flat) / max(total, 1),
        "think_tag_rate": sum(has_tag_pair(record.output, "think") for record in flat) / max(total, 1),
        "choice_distribution": dict(sorted(pred_counts.items())),
        "finish_reasons": dict(sorted(finish_counts.items())),
        "avg_response_chars": sum(response_chars) / max(len(response_chars), 1),
        "median_response_chars": statistics.median(response_chars) if response_chars else 0,
    }
    if response_tokens:
        metrics["avg_response_tokens"] = sum(response_tokens) / len(response_tokens)
        metrics["median_response_tokens"] = statistics.median(response_tokens)
    if n_samples == 4:
        metrics["pass_at_4"] = metrics["pass_at_4"]
    return metrics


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
        "pred": record.pred,
        "correct": record.correct,
        "has_answer_tag": record.has_answer_tag,
        "strict_answer_only": record.strict_answer_only,
        "finish_reason": record.finish_reason,
        "response_chars": record.response_chars,
        "response_tokens": record.response_tokens,
    }


def write_outputs(
    out_dir: Path,
    records_by_question: list[list[SampleRecord]],
    summary: dict[str, Any],
    prompt_text: str,
    assistant_prefill: str | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    flat = [record for group in records_by_question for record in group]
    with (out_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    (out_dir / "prompt.txt").write_text(prompt_text, encoding="utf-8")
    if assistant_prefill:
        (out_dir / "assistant_prefill.txt").write_text(assistant_prefill, encoding="utf-8")
    write_jsonl(out_dir / "responses.jsonl", [record_to_json(record) for record in flat])

    per_question = []
    for group in records_by_question:
        preds = [record.pred for record in group]
        per_question.append(
            {
                "subset_i": group[0].subset_i,
                "row_i": group[0].row_i,
                "idx": group[0].idx,
                "gold": group[0].gold,
                "preds": preds,
                "majority_pred": majority_vote(preds),
                "sample_accuracy": sum(record.correct for record in group) / max(len(group), 1),
                "pass": any(record.correct for record in group),
                "prompt": group[0].prompt,
            }
        )
    write_jsonl(out_dir / "per_question.jsonl", per_question)

    # Compatibility with scripts/view_val_outputs.py.
    val_rows = []
    for record in flat:
        val_rows.append(
            {
                "input": record.rendered_prompt,
                "output": record.output,
                "gts": record.gold,
                "pred": record.pred,
                "acc": int(record.correct),
                "q_idx": record.subset_i,
                "sample_idx": record.sample_i,
            }
        )
    write_jsonl(out_dir / "val_outputs" / "0.jsonl", val_rows)


def print_summary_table(console: Any, summary: dict[str, Any]) -> None:
    from rich import box
    from rich.table import Table

    metrics = summary["metrics"]
    table = Table(title="Prompt-File Eval Summary", box=box.SQUARE)
    table.add_column("metric")
    table.add_column("value", justify="right")
    for key in [
        "questions",
        "samples_per_question",
        "total_samples",
        "sample_accuracy",
        "majority_accuracy",
        "pass_at_4" if "pass_at_4" in metrics else f"pass_at_{metrics['samples_per_question']}",
        "parse_rate",
        "answer_tag_rate",
        "strict_answer_only_rate",
        "reasoning_tag_rate",
        "think_tag_rate",
        "avg_response_chars",
        "median_response_chars",
    ]:
        value = metrics.get(key)
        if isinstance(value, float):
            value_text = f"{value:.4f}"
        else:
            value_text = str(value)
        table.add_row(key, value_text)
    table.add_row("choice_distribution", " ".join(f"{k}:{v}" for k, v in metrics["choice_distribution"].items()))
    table.add_row("finish_reasons", " ".join(f"{k}:{v}" for k, v in metrics["finish_reasons"].items()))
    console.print(table)


def render_browser_question(
    console: Any,
    records_by_question: list[list[SampleRecord]],
    question_i: int,
    sample_i: int,
) -> None:
    from rich import box
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    group = records_by_question[question_i]
    sample_i = max(0, min(sample_i, len(group) - 1))
    selected = group[sample_i]
    preds = [record.pred or "NA" for record in group]
    title = (
        f"Question {question_i}/{len(records_by_question) - 1}  "
        f"row={selected.row_i} idx={selected.idx} gold={selected.gold}  "
        f"pass={'yes' if any(record.correct for record in group) else 'no'}  "
        f"majority={majority_vote([record.pred for record in group]) or 'NA'}"
    )
    console.rule(title)
    console.print(Panel(Text(selected.prompt, overflow="fold"), title="Dataset Prompt", border_style="blue"))

    table = Table(title="Samples", box=box.SQUARE)
    table.add_column("i", justify="right")
    table.add_column("pred", justify="center")
    table.add_column("ok", justify="center")
    table.add_column("tag", justify="center")
    table.add_column("strict", justify="center")
    table.add_column("finish", justify="center")
    table.add_column("chars", justify="right")
    table.add_column("preview")
    for record in group:
        style = "bold cyan" if record.sample_i == sample_i else ("green" if record.correct else "red")
        table.add_row(
            str(record.sample_i),
            record.pred or "NA",
            "Y" if record.correct else "N",
            "Y" if record.has_answer_tag else "N",
            "Y" if record.strict_answer_only else "N",
            record.finish_reason or "NA",
            str(record.response_chars),
            compact(record.output, 90),
            style=style,
        )
    console.print(table)
    style = "green" if selected.correct else "red"
    console.print(
        Panel(
            Text(selected.output, overflow="fold"),
            title=f"Response sample {sample_i} | preds={preds}",
            border_style=style,
        )
    )


def show_browser_help(console: Any) -> None:
    from rich.panel import Panel

    console.print(
        Panel(
            "n / Enter: next question\n"
            "p: previous question\n"
            "r: random question\n"
            "g <i>: goto question index\n"
            "s <i>: show sample index for current question\n"
            "w: next question with no correct sample\n"
            "b: previous question with no correct sample\n"
            "prompt: show rendered chat prompt\n"
            "help: show this help\n"
            "q: quit",
            title="Browser Commands",
            border_style="cyan",
        )
    )


def browse_responses(records_by_question: list[list[SampleRecord]], summary: dict[str, Any], seed: int) -> None:
    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text

    console = Console()
    rng = random.Random(seed)
    question_i = 0
    sample_i = 0
    print_summary_table(console, summary)
    show_browser_help(console)

    while True:
        render_browser_question(console, records_by_question, question_i, sample_i)
        try:
            command = input("prompt-eval> ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            return
        parts = command.split()
        op = parts[0].lower() if parts else "n"
        try:
            if op in {"q", "quit", "exit"}:
                return
            if op in {"help", "h", "?"}:
                show_browser_help(console)
            elif op in {"n", "next", ""}:
                question_i = min(question_i + 1, len(records_by_question) - 1)
                sample_i = 0
            elif op in {"p", "prev", "previous"}:
                question_i = max(question_i - 1, 0)
                sample_i = 0
            elif op in {"r", "rand", "random"}:
                question_i = rng.randrange(len(records_by_question))
                sample_i = 0
            elif op == "g":
                question_i = max(0, min(int(parts[1]), len(records_by_question) - 1))
                sample_i = 0
            elif op == "s":
                sample_i = max(0, min(int(parts[1]), len(records_by_question[question_i]) - 1))
            elif op == "w":
                for offset in range(1, len(records_by_question) + 1):
                    candidate = (question_i + offset) % len(records_by_question)
                    if not any(record.correct for record in records_by_question[candidate]):
                        question_i = candidate
                        sample_i = 0
                        break
            elif op == "b":
                for offset in range(1, len(records_by_question) + 1):
                    candidate = (question_i - offset) % len(records_by_question)
                    if not any(record.correct for record in records_by_question[candidate]):
                        question_i = candidate
                        sample_i = 0
                        break
            elif op == "prompt":
                console.print(
                    Panel(
                        Text(records_by_question[question_i][0].rendered_prompt, overflow="fold"),
                        title=f"Rendered Prompt for question {question_i}",
                        border_style="magenta",
                    )
                )
            else:
                console.print(f"[red]Unknown command:[/red] {command!r}")
        except (IndexError, ValueError):
            console.print(f"[red]Bad command arguments:[/red] {command!r}")


def evaluate(args: argparse.Namespace) -> tuple[list[list[SampleRecord]], dict[str, Any], Path]:
    prompt_file = args.prompt_file.expanduser().resolve()
    if not prompt_file.exists():
        raise SystemExit(f"Prompt file does not exist: {prompt_file}")
    prompt_text = prompt_file.read_text(encoding="utf-8").strip()
    if not prompt_text:
        raise SystemExit(f"Prompt file is empty: {prompt_file}")
    assistant_prefill = args.assistant_prefill
    if args.assistant_prefill_file is not None:
        prefill_file = args.assistant_prefill_file.expanduser().resolve()
        if not prefill_file.exists():
            raise SystemExit(f"--assistant-prefill-file does not exist: {prefill_file}")
        file_prefill = prefill_file.read_text(encoding="utf-8")
        assistant_prefill = f"{assistant_prefill or ''}{file_prefill}"

    data_path = resolve_dataset_path(args)
    rows = load_examples(data_path)
    subset = choose_subset(rows, args.n_questions, args.subset_mode, args.seed)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_slug = sanitize_slug(args.dataset_path.stem if args.dataset_path else f"{args.dataset}_{args.split}")
    prompt_slug = sanitize_slug(prompt_file.stem)
    out_dir = args.output_dir.expanduser().resolve() / f"{dataset_slug}_{prompt_slug}_{stamp}"
    cache_dir = args.cache_dir.expanduser().resolve()

    model_spec = resolve_model_spec(args.model, args.checkpoint, cache_dir, args.sft_lora_alpha)

    print(f"Dataset: {data_path} ({len(rows)} rows, evaluating {len(subset)})", flush=True)
    print(f"Prompt file: {prompt_file}", flush=True)
    if assistant_prefill:
        print(f"Assistant prefill: {len(assistant_prefill)} chars (inside <think>)", flush=True)
        if not args.enable_thinking:
            print(
                "Assistant prefill: rendering the chat template with "
                "enable_thinking=True so Qwen3 does not inject an empty closed <think> block.",
                flush=True,
            )
    print(f"Model: {model_spec.display}", flush=True)
    print(f"Output dir: {out_dir}", flush=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    print(f"Loading tokenizer from {model_spec.tokenizer_path}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_spec.tokenizer_path, trust_remote_code=True)
    prompts = [
        render_chat_prompt(
            tokenizer,
            prompt_text,
            row,
            enable_thinking=args.enable_thinking,
            force_template=args.prompt_as_template,
            assistant_prefill=assistant_prefill,
        )
        for row in subset
    ]

    if args.tensor_parallel_size > 0:
        tp_size = args.tensor_parallel_size
    else:
        import torch

        tp_size = max(torch.cuda.device_count(), 1)

    llm_kwargs = {
        "model": model_spec.model_for_vllm,
        "tokenizer": model_spec.tokenizer_path,
        "trust_remote_code": True,
        "dtype": args.dtype,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "tensor_parallel_size": tp_size,
        "enable_lora": model_spec.adapter_path is not None,
    }
    if model_spec.adapter_path is not None:
        llm_kwargs["max_lora_rank"] = args.max_lora_rank

    print(f"Constructing vLLM engine (tp={tp_size})", flush=True)
    llm = LLM(**llm_kwargs)

    lora_request = None
    if model_spec.adapter_path is not None:
        from vllm.lora.request import LoRARequest

        lora_request = LoRARequest("prompt_file_eval", 1, model_spec.adapter_path)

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
        outputs = llm.generate(
            prompt_chunk,
            sampling_params,
            lora_request=lora_request,
            use_tqdm=False,
        )
        for row, rendered_prompt, request_out in zip(chunk, prompt_chunk, outputs):
            group: list[SampleRecord] = []
            for sample_i, completion in enumerate(request_out.outputs):
                text = completion.text
                pred, has_answer_tag = extract_answer_letter(text)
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
                        pred=pred,
                        correct=pred == row.answer,
                        has_answer_tag=has_answer_tag,
                        strict_answer_only=STRICT_ANSWER_ONLY_RE.match(text) is not None,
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
        "dataset": args.dataset,
        "split": args.split,
        "subset_mode": args.subset_mode,
        "seed": args.seed,
        "prompt_file": str(prompt_file),
        "prompt_as_template": bool(args.prompt_as_template or prompt_uses_row_template(prompt_text)),
        "model": model_spec.display,
        "base_model": args.model,
        "checkpoint": args.checkpoint,
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "n_samples": args.n_samples,
            "enable_thinking": args.enable_thinking,
            "assistant_prefill": bool(assistant_prefill),
            "assistant_prefill_chars": len(assistant_prefill or ""),
            "assistant_prefill_file": str(args.assistant_prefill_file) if args.assistant_prefill_file else None,
        },
        "metrics": metrics,
        "output_dir": str(out_dir),
    }
    write_outputs(out_dir, records_by_question, summary, prompt_text, assistant_prefill)
    return records_by_question, summary, out_dir


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt_file", nargs="?", type=Path, default=DEFAULT_PROMPT_FILE)
    ap.add_argument("--dataset", default="chemistry")
    ap.add_argument("--split", choices=["train", "test"], default="test")
    ap.add_argument("--dataset-path", type=Path, help="Explicit SciKnowEval JSONL path; overrides --dataset/--split.")
    ap.add_argument("--data-root", type=Path, default=PROJECT_ROOT)
    ap.add_argument("--model", "--base-model", default="Qwen/Qwen3-8B")
    ap.add_argument(
        "--checkpoint",
        help=(
            "Optional adapter/full checkpoint. Accepts base/none, a LoRA adapter dir, "
            "a global_step_N dir, or a run dir with checkpoints."
        ),
    )
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--sft-lora-alpha", type=int, default=64)
    ap.add_argument("--n-questions", type=int, default=200)
    ap.add_argument("--subset-mode", choices=["first", "random"], default="first")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-model-len", type=int, default=10240)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--tensor-parallel-size", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-lora-rank", type=int, default=64)
    ap.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Pass enable_thinking=True to the Qwen chat template. Default keeps Qwen3 thinking disabled.",
    )
    ap.add_argument(
        "--prompt-as-template",
        action="store_true",
        help="Force prompt file to be rendered as one user template. Use {prompt}, {question}, {choices}, or {idx}.",
    )
    ap.add_argument(
        "--assistant-prefill",
        help=(
            "Raw text appended after the assistant generation prompt before sampling. "
            "Supports {system_prompt}, {prompt}, {question}, {choices}, and {idx}."
        ),
    )
    ap.add_argument(
        "--assistant-prefill-file",
        type=Path,
        help=(
            "Read additional assistant prefill text from a file. If --assistant-prefill is also set, "
            "the file text is appended after it."
        ),
    )
    ap.add_argument("--no-browser", action="store_true", help="Do not enter the interactive response browser.")
    ap.add_argument(
        "--force-browser",
        action="store_true",
        help="Enter the browser even if stdin is not a TTY.",
    )
    ap.add_argument(
        "--write-default-prompt",
        type=Path,
        help="Write the current repo-standard SciKnowEval system prompt to this path and exit.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    if args.write_default_prompt is not None:
        out = args.write_default_prompt.expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(DEFAULT_SYSTEM_PROMPT + "\n", encoding="utf-8")
        print(f"Wrote default prompt to {out}")
        return

    records_by_question, summary, out_dir = evaluate(args)
    try:
        from rich.console import Console
    except ImportError:
        print(json.dumps(summary["metrics"], indent=2))
        print(f"Outputs written to {out_dir}")
        return

    console = Console()
    print_summary_table(console, summary)
    console.print(f"[cyan]Outputs written to {out_dir}[/cyan]")
    if not args.no_browser and (sys.stdin.isatty() or args.force_browser):
        browse_responses(records_by_question, summary, args.seed)
    elif not args.no_browser:
        console.print("[yellow]stdin is not a TTY; skipping browser. Use --force-browser to override.[/yellow]")


if __name__ == "__main__":
    main()
