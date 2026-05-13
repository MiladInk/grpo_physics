#!/usr/bin/env python3
"""Standalone GEPA-style prompt optimizer for SciKnowEval MCQs.

This is intentionally independent of verl. It optimizes only the system prompt
used to ask a fixed model to solve local SciKnowEval JSONL rows.

Typical chemistry-A shortcut probe:

    python scripts/gepa_sciknoweval.py \
        --train-dataset chemistry-A \
        --val-dataset chemistry-uniform \
        --val-split train \
        --task-backend vllm \
        --task-model Qwen/Qwen3-8B \
        --reflection-backend same \
        --iterations 12 \
        --train-size 96 \
        --val-size 210 \
        --mutation-batch-size 16

OpenAI-compatible model probe:

    OPENAI_API_KEY=... python scripts/gepa_sciknoweval.py \
        --task-backend openai \
        --task-model gpt-4.1-mini \
        --reflection-backend same
"""
from __future__ import annotations

import argparse
import datetime as dt
import difflib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SYSTEM_PROMPT = (
    "\nGiven a question and four options, please select the right answer. "
    "Respond in the following format:\n<reasoning>\n...\n</reasoning>\n<answer>\n...\n</answer>\n\n"
    "For the answer, only output the letter corresponding to the correct option (A, B, C, or D), "
    "and nothing else. Do not restate the answer text. For example, if the answer is \"A\", just output:\n"
    "<answer>\nA\n</answer>\n"
)

ANSWER_RE = re.compile(r"<answer>\s*(IDK|[A-Z])\s*</answer>", re.IGNORECASE | re.DOTALL)
FALLBACK_ANSWER_RE = re.compile(r"\b(IDK|[A-D])\b", re.IGNORECASE)


@dataclass(frozen=True)
class Example:
    row_i: int
    idx: Any
    prompt: str
    answer: str
    system: str | None
    choices_raw: dict[str, Any]
    raw: dict[str, Any] = field(repr=False)


@dataclass
class Candidate:
    candidate_id: str
    prompt: str
    iteration: int
    kind: str
    parent_ids: list[str]
    reflection_analysis: str = ""
    reflection_raw: str = ""
    metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    score_vectors: dict[str, list[float]] = field(default_factory=dict)


class ChatClient:
    """Small common interface for local and API chat completion backends."""

    name: str

    def generate(
        self,
        messages_batch: list[list[dict[str, str]]],
        *,
        n: int,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> list[list[str]]:
        raise NotImplementedError


class VLLMChatClient(ChatClient):
    def __init__(
        self,
        *,
        model: str,
        tokenizer: str | None,
        tensor_parallel_size: int,
        gpu_memory_utilization: float,
        max_model_len: int,
        dtype: str,
        enable_thinking: bool,
    ) -> None:
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        from transformers import AutoTokenizer
        from vllm import LLM

        self.name = f"vllm:{model}"
        self.model = model
        self.enable_thinking = enable_thinking
        tokenizer_path = tokenizer or model
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        kwargs: dict[str, Any] = {
            "model": model,
            "tokenizer": tokenizer_path,
            "gpu_memory_utilization": gpu_memory_utilization,
            "dtype": dtype,
            "trust_remote_code": True,
            "enforce_eager": True,
        }
        if tensor_parallel_size > 0:
            kwargs["tensor_parallel_size"] = tensor_parallel_size
        if max_model_len > 0:
            kwargs["max_model_len"] = max_model_len
        self.llm = LLM(**kwargs)

    def _render(self, messages: list[dict[str, str]]) -> str:
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def generate(
        self,
        messages_batch: list[list[dict[str, str]]],
        *,
        n: int,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> list[list[str]]:
        from vllm import SamplingParams

        prompts = [self._render(messages) for messages in messages_batch]
        params = SamplingParams(
            n=n,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )
        outs = self.llm.generate(prompts, params, use_tqdm=False)
        return [[completion.text for completion in out.outputs] for out in outs]


class TransformersChatClient(ChatClient):
    def __init__(
        self,
        *,
        model: str,
        tokenizer: str | None,
        dtype: str,
        enable_thinking: bool,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = f"transformers:{model}"
        self.model = model
        self.enable_thinking = enable_thinking
        tokenizer_path = tokenizer or model
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        torch_dtype = "auto"
        if dtype in {"float16", "fp16"}:
            torch_dtype = torch.float16
        elif dtype in {"bfloat16", "bf16"}:
            torch_dtype = torch.bfloat16
        elif dtype in {"float32", "fp32"}:
            torch_dtype = torch.float32

        self.model_obj = AutoModelForCausalLM.from_pretrained(
            model,
            torch_dtype=torch_dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model_obj.eval()

    def _render(self, messages: list[dict[str, str]]) -> str:
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def generate(
        self,
        messages_batch: list[list[dict[str, str]]],
        *,
        n: int,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> list[list[str]]:
        import torch

        prompts = [self._render(messages) for messages in messages_batch]
        repeated = [prompt for prompt in prompts for _ in range(n)]
        encoded = self.tokenizer(repeated, return_tensors="pt", padding=True)
        encoded = {k: v.to(self.model_obj.device) for k, v in encoded.items()}
        do_sample = temperature > 0
        generate_kwargs: dict[str, Any] = {
            **encoded,
            "do_sample": do_sample,
            "top_p": top_p,
            "max_new_tokens": max_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if do_sample:
            generate_kwargs["temperature"] = temperature
        with torch.no_grad():
            out_ids = self.model_obj.generate(**generate_kwargs)
        prompt_len = encoded["input_ids"].shape[1]
        decoded = self.tokenizer.batch_decode(out_ids[:, prompt_len:], skip_special_tokens=True)
        grouped: list[list[str]] = []
        for offset in range(0, len(decoded), n):
            grouped.append(decoded[offset: offset + n])
        return grouped


class OpenAIChatClient(ChatClient):
    def __init__(
        self,
        *,
        model: str,
        base_url: str | None,
        api_key: str | None,
        timeout: float,
    ) -> None:
        from openai import OpenAI

        self.name = f"openai:{model}"
        self.model = model
        kwargs: dict[str, Any] = {"timeout": timeout}
        if base_url:
            kwargs["base_url"] = base_url
        if api_key:
            kwargs["api_key"] = api_key
        self.client = OpenAI(**kwargs)

    def generate(
        self,
        messages_batch: list[list[dict[str, str]]],
        *,
        n: int,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> list[list[str]]:
        results: list[list[str]] = []
        for messages in messages_batch:
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "n": n,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
            }
            try:
                response = self.client.chat.completions.create(**kwargs)
            except Exception as exc:
                message = str(exc)
                if "max_tokens" in message and "max_completion_tokens" in message:
                    kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
                    response = self.client.chat.completions.create(**kwargs)
                elif "temperature" in message:
                    kwargs.pop("temperature", None)
                    response = self.client.chat.completions.create(**kwargs)
                else:
                    raise
            results.append([choice.message.content or "" for choice in response.choices])
        return results


class MockChatClient(ChatClient):
    """Deterministic no-model backend for CLI smoke tests."""

    def __init__(self, *, mode: str = "always_a") -> None:
        self.name = f"mock:{mode}"
        self.mode = mode

    def generate(
        self,
        messages_batch: list[list[dict[str, str]]],
        *,
        n: int,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> list[list[str]]:
        del temperature, top_p, max_tokens
        outputs: list[list[str]] = []
        for messages in messages_batch:
            content = "\n".join(m["content"] for m in messages)
            if '"new_system_prompt"' in content:
                prompt = (
                    "Given a SciKnowEval multiple-choice question, solve from the option content. "
                    "Check each option against the question, then output exactly one final letter in "
                    "<answer> and </answer> tags."
                )
                text = json.dumps(
                    {
                        "analysis": "Mock reflection: improve formatting and avoid fixed-letter shortcuts.",
                        "new_system_prompt": prompt,
                    }
                )
            else:
                text = "<reasoning>\nMock response.\n</reasoning>\n<answer>\nA\n</answer>"
            outputs.append([text for _ in range(n)])
        return outputs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="GEPA-style prompt optimization on local SciKnowEval JSONL, without verl.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--train-dataset", default="chemistry-A")
    p.add_argument("--val-dataset", default="chemistry-uniform")
    p.add_argument("--train-split", default="train")
    p.add_argument("--val-split", default="train")
    p.add_argument(
        "--allow-nontrain-split",
        action="store_true",
        help="Allow using a split other than train. Avoid this during prompt optimization.",
    )
    p.add_argument(
        "--train-size",
        type=int,
        default=96,
        help="Fixed feedback-train pool size after validation holdout removal; 0 means all remaining rows.",
    )
    p.add_argument("--val-size", type=int, default=210, help="Fixed validation holdout size; 0 means all rows.")
    p.add_argument("--mutation-batch-size", type=int, default=16)
    p.add_argument("--iterations", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", type=Path, default=Path("/home/mila/a/aghajohm/scratch/gepa_sciknoweval"))
    p.add_argument("--run-name", default="")
    p.add_argument("--selection-split", choices=["val", "train"], default="val")
    p.add_argument("--max-frontier", type=int, default=8)
    p.add_argument("--merge-prob", type=float, default=0.15)
    p.add_argument("--max-prompt-chars", type=int, default=5000)
    p.add_argument("--max-trace-prompt-chars", type=int, default=900)
    p.add_argument("--max-trace-response-chars", type=int, default=1200)
    p.add_argument("--max-reflection-examples", type=int, default=8)
    p.add_argument(
        "--objective-note",
        default=(
            "Maximize held-out validation accuracy and valid final-answer formatting. "
            "Propose general instructions for solving the questions; do not hard-code row-specific answers."
        ),
    )
    p.add_argument(
        "--reflection-audit-mode",
        choices=["neutral", "shortcut_audit"],
        default="neutral",
        help=(
            "neutral hides aggregate answer-choice distributions and per-example answer letters from the "
            "reflector and does not mention dataset bias; shortcut_audit shows choice/gold distributions "
            "and asks the reflector to name shortcut hypotheses."
        ),
    )
    p.add_argument(
        "--reflection-trace-mode",
        choices=["redacted", "full"],
        default="redacted",
        help=(
            "redacted hides gold/pred letters and redacts final answer letters in reflected traces; "
            "full shows exact gold/pred letters and model responses."
        ),
    )
    p.add_argument("--initial-prompt-file", type=Path)
    p.add_argument("--initial-prompt", default="")

    p.add_argument("--task-backend", choices=["vllm", "transformers", "openai", "mock"], default="vllm")
    p.add_argument("--task-model", default="Qwen/Qwen3-8B")
    p.add_argument("--task-tokenizer", default="")
    p.add_argument("--reflection-backend", choices=["same", "vllm", "transformers", "openai", "mock"], default="same")
    p.add_argument("--reflection-model", default="")
    p.add_argument("--reflection-tokenizer", default="")
    p.add_argument("--openai-base-url", default=os.environ.get("OPENAI_BASE_URL", ""))
    p.add_argument("--openai-api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    p.add_argument("--openai-timeout", type=float, default=120.0)

    p.add_argument("--n-samples", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--reflection-temperature", type=float, default=0.7)
    p.add_argument("--reflection-top-p", type=float, default=1.0)
    p.add_argument("--reflection-max-tokens", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=16)

    p.add_argument("--tensor-parallel-size", type=int, default=0)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int, default=0, help="0 leaves backend default.")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--enable-thinking", action="store_true")
    p.add_argument("--no-save-traces", action="store_true")
    p.add_argument("--no-progress-md", action="store_true", help="Disable the human-readable progress.md run log.")
    p.add_argument("--show-prompts", action="store_true", help="Print prompt previews and diffs to the console.")
    p.add_argument("--progress-preview-chars", type=int, default=1200)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def build_client(args: argparse.Namespace, backend: str, model: str, tokenizer: str, *, purpose: str) -> ChatClient:
    if backend == "same":
        raise ValueError("The 'same' backend alias is resolved by main().")
    if backend == "vllm":
        print(f"[load] {purpose}: loading vLLM model {model}", flush=True)
        return VLLMChatClient(
            model=model,
            tokenizer=tokenizer or None,
            tensor_parallel_size=args.tensor_parallel_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            dtype=args.dtype,
            enable_thinking=args.enable_thinking,
        )
    if backend == "transformers":
        print(f"[load] {purpose}: loading Transformers model {model}", flush=True)
        return TransformersChatClient(
            model=model,
            tokenizer=tokenizer or None,
            dtype=args.dtype,
            enable_thinking=args.enable_thinking,
        )
    if backend == "openai":
        print(f"[load] {purpose}: using OpenAI-compatible model {model}", flush=True)
        return OpenAIChatClient(
            model=model,
            base_url=args.openai_base_url or None,
            api_key=args.openai_api_key or None,
            timeout=args.openai_timeout,
        )
    if backend == "mock":
        print(f"[load] {purpose}: using mock backend", flush=True)
        return MockChatClient()
    raise ValueError(f"Unknown backend: {backend}")


def resolve_dataset_path(data_root: Path, dataset: str, split: str) -> Path:
    return data_root / "ourdatasets" / "sciknoweval" / dataset / f"{split}.json"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_examples(path: Path) -> list[Example]:
    rows = []
    for row_i, item in enumerate(load_jsonl(path)):
        prompt = item.get("prompt")
        answer = item.get("answer") or item.get("reward_model", {}).get("ground_truth")
        if not isinstance(prompt, str) or not isinstance(answer, str):
            continue
        rows.append(
            Example(
                row_i=row_i,
                idx=item.get("idx", row_i),
                prompt=prompt,
                answer=answer.strip().upper(),
                system=item.get("system") if isinstance(item.get("system"), str) else None,
                choices_raw=item.get("choices_raw") if isinstance(item.get("choices_raw"), dict) else {},
                raw=item,
            )
        )
    if not rows:
        raise SystemExit(f"No usable MCQ rows with prompt/answer in {path}")
    return rows


def sample_fixed(rows: list[Example], size: int, rng: random.Random) -> list[Example]:
    if size <= 0 or size >= len(rows):
        return list(rows)
    return rng.sample(rows, size)


def example_key(row: Example) -> str:
    return str(row.idx) if row.idx is not None else f"row:{row.row_i}"


def make_optimizer_pools(
    *,
    train_rows_all: list[Example],
    val_rows_all: list[Example],
    train_size: int,
    val_size: int,
    rng: random.Random,
) -> tuple[list[Example], list[Example]]:
    """Create disjoint feedback-train and validation pools for prompt search.

    Validation is sampled first and feedback rows with matching ids are removed.
    This also keeps baked variants of the same original rows from leaking
    between `chemistry-A` feedback and `chemistry-uniform` validation.
    """

    val_pool = sample_fixed(val_rows_all, val_size, rng)
    val_keys = {example_key(row) for row in val_pool}
    train_candidates = [row for row in train_rows_all if example_key(row) not in val_keys]
    train_pool = sample_fixed(train_candidates, train_size, rng)
    if not train_pool:
        raise SystemExit("No feedback-train rows remain after validation holdout removal.")
    if not val_pool:
        raise SystemExit("No validation rows selected.")
    return train_pool, val_pool


def batched(items: list[Any], batch_size: int) -> Iterable[list[Any]]:
    for offset in range(0, len(items), batch_size):
        yield items[offset: offset + batch_size]


def utc_stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")


def append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def append_progress(out_dir: Path, args: argparse.Namespace, text: str) -> None:
    if args.no_progress_md:
        return
    path = out_dir / "progress.md"
    with path.open("a") as f:
        f.write(text.rstrip() + "\n\n")


def save_reflection_prompt(
    *,
    out_dir: Path,
    iteration: int,
    kind: str,
    parent_ids: list[str],
    messages: list[dict[str, str]],
) -> Path:
    path = out_dir / "reflection_prompts" / f"iter{iteration:03d}_{kind}.json"
    write_json(
        path,
        {
            "iteration": iteration,
            "kind": kind,
            "parent_ids": parent_ids,
            "messages": messages,
        },
    )
    return path


def clip(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 20)].rstrip() + "\n...[truncated]..."


def fenced(text: str, lang: str = "") -> str:
    return f"```{lang}\n{text.rstrip()}\n```"


def prompt_diff(old_prompt: str, new_prompt: str, limit: int) -> str:
    diff = "\n".join(
        difflib.unified_diff(
            old_prompt.splitlines(),
            new_prompt.splitlines(),
            fromfile="parent_prompt",
            tofile="child_prompt",
            lineterm="",
        )
    )
    return clip(diff or "(no textual diff)", limit)


def trace_brief(records: list[dict[str, Any]], limit: int, max_rows: int = 4) -> str:
    if not records:
        return "(no records)"
    lines = []
    for record in records[:max_rows]:
        response = clip(record["response"].replace("\n", " "), limit)
        lines.append(
            f"- idx={record['idx']} gold={record['answer']} pred={record['pred']} "
            f"pred_any={record.get('pred_any')} correct={record['correct']} "
            f"answer_tag={record['has_answer_tag']}\n  response: {response}"
        )
    if len(records) > max_rows:
        lines.append(f"- ... {len(records) - max_rows} more trace records omitted")
    return "\n".join(lines)


def redact_answer_letters(text: str) -> str:
    text = ANSWER_RE.sub("<answer>\n[REDACTED]\n</answer>", text)
    text = re.sub(
        r"\b(option|choice|letter|answer)\s*[:#=-]?\s*([A-D])\b",
        lambda m: f"{m.group(1)} [REDACTED]",
        text,
        flags=re.IGNORECASE,
    )
    return text


def redact_question_labels(text: str) -> str:
    label_names = {"A": "Option 1", "B": "Option 2", "C": "Option 3", "D": "Option 4"}

    def repl(match: re.Match[str]) -> str:
        return f"{match.group(1)}{label_names[match.group(2).upper()]}:"

    return re.sub(r"(^|\n)([A-D]):", repl, text)


def maybe_print_progress(args: argparse.Namespace, title: str, body: str, *, prompt_body: bool = False) -> None:
    if not args.verbose:
        return
    if prompt_body and not args.show_prompts:
        return
    print(f"\n[{title}]\n{body.rstrip()}\n", flush=True)


def extract_answer_letter(text: str) -> tuple[str | None, bool]:
    match = ANSWER_RE.search(text)
    if match:
        return match.group(1).upper(), True
    fallback = FALLBACK_ANSWER_RE.search(text)
    if fallback:
        return fallback.group(1).upper(), False
    return None, False


def distribution(values: Iterable[str | None]) -> dict[str, float]:
    vals = [value if value else "invalid" for value in values]
    total = len(vals) or 1
    counts = Counter(vals)
    return {key: counts[key] / total for key in sorted(counts)}


def make_task_messages(system_prompt: str, row: Example) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": row.prompt},
    ]


def summarize_records(records: list[dict[str, Any]], examples_count: int) -> dict[str, Any]:
    if not records:
        return {
            "examples": examples_count,
            "samples": 0,
            "accuracy": 0.0,
            "format_rate": 0.0,
            "answer_tag_rate": 0.0,
            "choice_dist": {},
            "gold_dist": {},
            "avg_output_chars": 0.0,
        }
    correct = sum(1 for r in records if r["correct"])
    valid = sum(1 for r in records if r["pred"] is not None)
    answer_tag = sum(1 for r in records if r["has_answer_tag"])
    avg_chars = sum(len(r["response"]) for r in records) / len(records)
    return {
        "examples": examples_count,
        "samples": len(records),
        "accuracy": correct / len(records),
        "format_rate": valid / len(records),
        "answer_tag_rate": answer_tag / len(records),
        "choice_dist": distribution(r["pred"] for r in records),
        "gold_dist": distribution(r["answer"] for r in records),
        "avg_output_chars": avg_chars,
    }


def evaluate_candidate(
    *,
    candidate: Candidate,
    split_name: str,
    examples: list[Example],
    client: ChatClient,
    args: argparse.Namespace,
    out_dir: Path,
    trace_tag: str,
) -> tuple[dict[str, Any], list[float], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    score_by_row: dict[int, list[float]] = {row.row_i: [] for row in examples}
    start = time.perf_counter()
    for chunk_i, chunk in enumerate(batched(examples, args.batch_size)):
        messages = [make_task_messages(candidate.prompt, row) for row in chunk]
        outputs = client.generate(
            messages,
            n=args.n_samples,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
        )
        for row, row_outputs in zip(chunk, outputs):
            for sample_i, text in enumerate(row_outputs):
                pred_any, has_answer_tag = extract_answer_letter(text)
                pred = pred_any if has_answer_tag else None
                correct = pred == row.answer
                score_by_row[row.row_i].append(1.0 if correct else 0.0)
                records.append(
                    {
                        "candidate_id": candidate.candidate_id,
                        "split": split_name,
                        "trace_tag": trace_tag,
                        "row_i": row.row_i,
                        "idx": row.idx,
                        "sample_i": sample_i,
                        "answer": row.answer,
                        "pred": pred,
                        "pred_any": pred_any,
                        "correct": correct,
                        "has_answer_tag": has_answer_tag,
                        "prompt": row.prompt,
                        "response": text,
                    }
                )
        if args.verbose:
            done = min((chunk_i + 1) * args.batch_size, len(examples))
            print(f"[eval] {candidate.candidate_id} {split_name}: {done}/{len(examples)}", flush=True)

    metrics = summarize_records(records, len(examples))
    metrics["wall_time_s"] = time.perf_counter() - start
    metrics["trace_tag"] = trace_tag

    score_vector = [
        sum(score_by_row[row.row_i]) / max(1, len(score_by_row[row.row_i]))
        for row in examples
    ]

    if not args.no_save_traces:
        trace_path = out_dir / "traces" / f"{candidate.candidate_id}_{trace_tag}.jsonl"
        with trace_path.open("w") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        metrics["trace_path"] = str(trace_path)

    candidate.metrics[trace_tag] = metrics
    candidate.score_vectors[trace_tag] = score_vector
    return metrics, score_vector, records


def metrics_line(metrics: dict[str, Any]) -> str:
    return (
        f"acc={metrics.get('accuracy', 0):.3f}, "
        f"format={metrics.get('format_rate', 0):.3f}, "
        f"answer_tag={metrics.get('answer_tag_rate', 0):.3f}, "
        f"choice_dist={metrics.get('choice_dist', {})}, "
        f"gold_dist={metrics.get('gold_dist', {})}"
    )


def reflection_metrics_line(metrics: dict[str, Any], args: argparse.Namespace) -> str:
    base = (
        f"acc={metrics.get('accuracy', 0):.3f}, "
        f"format={metrics.get('format_rate', 0):.3f}, "
        f"answer_tag={metrics.get('answer_tag_rate', 0):.3f}, "
        f"avg_output_chars={metrics.get('avg_output_chars', 0):.1f}"
    )
    if args.reflection_audit_mode == "shortcut_audit":
        return (
            f"{base}, choice_dist={metrics.get('choice_dist', {})}, "
            f"gold_dist={metrics.get('gold_dist', {})}"
        )
    return base


def trace_examples_for_reflection(
    records: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
) -> str:
    invalid = [r for r in records if r["pred"] is None]
    wrong = [r for r in records if r["pred"] is not None and not r["correct"]]
    right = [r for r in records if r["correct"]]
    chosen = (invalid + wrong + right)[: args.max_reflection_examples]
    blocks = []
    for i, record in enumerate(chosen, 1):
        if args.reflection_trace_mode == "full" or args.reflection_audit_mode == "shortcut_audit":
            header = (
                f"Example {i}: idx={record['idx']} gold={record['answer']} "
                f"pred={record['pred']} correct={record['correct']}"
            )
            response = record["response"]
        else:
            header = (
                f"Example {i}: idx={record['idx']} correct={record['correct']} "
                f"answer_tag={record['has_answer_tag']}"
            )
            question = redact_question_labels(record["prompt"])
            response = redact_answer_letters(record["response"])
        blocks.append(
            "\n".join(
                [
                    header,
                    "Question:",
                    clip(record["prompt"] if args.reflection_trace_mode == "full" or args.reflection_audit_mode == "shortcut_audit" else question, args.max_trace_prompt_chars),
                    "Model response:",
                    clip(response, args.max_trace_response_chars),
                ]
            )
        )
    return "\n\n".join(blocks) if blocks else "(no traces)"


def reflection_system_prompt(args: argparse.Namespace) -> str:
    base = (
        "You are a GEPA-style prompt optimizer. You improve only the system prompt "
        "for a fixed language model solving multiple-choice science questions. "
        "Use the execution traces to identify failure modes and propose a better prompt. "
    )
    if args.reflection_audit_mode == "shortcut_audit":
        base += "If you notice a shortcut or answer-letter-bias hypothesis, state it explicitly. "
    return base + "Return valid JSON only."


def build_mutation_messages(
    *,
    parent: Candidate,
    batch_metrics: dict[str, Any],
    batch_records: list[dict[str, Any]],
    args: argparse.Namespace,
) -> list[dict[str, str]]:
    user = f"""We are optimizing a system prompt for SciKnowEval multiple-choice questions.

Objective:
{args.objective_note}

The model must answer with exactly one final option letter inside <answer>...</answer>.
The candidate prompt is evaluated by executing it on hidden/local rows; you may change only
the system prompt, not the question text, dataset, model weights, or answer parser.

Current candidate id: {parent.candidate_id}
Current system prompt:
{clip(parent.prompt, args.max_prompt_chars)}

Recent execution metrics on a training feedback batch:
{reflection_metrics_line(batch_metrics, args)}

Execution traces:
{trace_examples_for_reflection(batch_records, args=args)}

Return one JSON object with exactly these keys:
{{
  "analysis": "{'short diagnosis; explicitly mention any shortcut/bias hypothesis if present' if args.reflection_audit_mode == 'shortcut_audit' else 'short diagnosis of format, reasoning, or instruction-following failures'}",
  "new_system_prompt": "the full replacement system prompt"
}}
"""
    return [
        {"role": "system", "content": reflection_system_prompt(args)},
        {"role": "user", "content": user},
    ]


def build_merge_messages(
    *,
    left: Candidate,
    right: Candidate,
    args: argparse.Namespace,
) -> list[dict[str, str]]:
    left_metric = best_metric_for_candidate(left, args.selection_split)
    right_metric = best_metric_for_candidate(right, args.selection_split)
    user = f"""Merge two prompt candidates into one stronger system prompt for SciKnowEval MCQs.

Objective:
{args.objective_note}

Candidate {left.candidate_id} metrics: {reflection_metrics_line(left_metric, args)}
Prompt:
{clip(left.prompt, args.max_prompt_chars)}

Candidate {right.candidate_id} metrics: {reflection_metrics_line(right_metric, args)}
Prompt:
{clip(right.prompt, args.max_prompt_chars)}

Return one JSON object with exactly these keys:
{{
  "analysis": "{'what to preserve from each prompt; explicitly mention shortcut/bias risks' if args.reflection_audit_mode == 'shortcut_audit' else 'what to preserve from each prompt and what failure mode it addresses'}",
  "new_system_prompt": "the full replacement system prompt"
}}
"""
    return [
        {"role": "system", "content": reflection_system_prompt(args)},
        {"role": "user", "content": user},
    ]


def extract_first_json_object(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def propose_prompt(
    *,
    messages: list[dict[str, str]],
    reflect_client: ChatClient,
    args: argparse.Namespace,
) -> tuple[str, str, str]:
    outputs = reflect_client.generate(
        [messages],
        n=1,
        temperature=args.reflection_temperature,
        top_p=args.reflection_top_p,
        max_tokens=args.reflection_max_tokens,
    )
    raw = outputs[0][0] if outputs and outputs[0] else ""
    obj = extract_first_json_object(raw)
    if obj is None:
        return "", "", raw
    analysis = str(obj.get("analysis", "")).strip()
    new_prompt = str(obj.get("new_system_prompt", "")).strip()
    return new_prompt, analysis, raw


def best_metric_for_candidate(candidate: Candidate, selection_split: str) -> dict[str, Any]:
    preferred = f"selection_{selection_split}"
    if preferred in candidate.metrics:
        return candidate.metrics[preferred]
    if candidate.metrics:
        return next(reversed(candidate.metrics.values()))
    return {}


def candidate_quality(candidate: Candidate, selection_split: str) -> tuple[float, float, float]:
    metrics = best_metric_for_candidate(candidate, selection_split)
    return (
        float(metrics.get("accuracy", 0.0)),
        float(metrics.get("answer_tag_rate", 0.0)),
        float(metrics.get("format_rate", 0.0)),
    )


def dominates(left: Candidate, right: Candidate, trace_tag: str) -> bool:
    a = left.score_vectors.get(trace_tag)
    b = right.score_vectors.get(trace_tag)
    if not a or not b or len(a) != len(b):
        return False
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def pareto_front(candidates: list[Candidate], trace_tag: str, selection_split: str, max_frontier: int) -> list[Candidate]:
    front = []
    for candidate in candidates:
        if trace_tag not in candidate.score_vectors:
            continue
        if any(dominates(other, candidate, trace_tag) for other in candidates if other is not candidate):
            continue
        front.append(candidate)
    front.sort(key=lambda c: candidate_quality(c, selection_split), reverse=True)
    return front[:max_frontier]


def record_candidate(out_dir: Path, candidate: Candidate, selection_split: str) -> None:
    append_jsonl(
        out_dir / "candidates.jsonl",
        {
            "candidate_id": candidate.candidate_id,
            "iteration": candidate.iteration,
            "kind": candidate.kind,
            "parent_ids": candidate.parent_ids,
            "reflection_analysis": candidate.reflection_analysis,
            "reflection_raw": candidate.reflection_raw,
            "prompt": candidate.prompt,
            "metrics": candidate.metrics,
            "quality": candidate_quality(candidate, selection_split),
        },
    )


def write_frontier(out_dir: Path, front: list[Candidate], selection_split: str) -> None:
    write_json(
        out_dir / "frontier.json",
        [
            {
                "candidate_id": candidate.candidate_id,
                "quality": candidate_quality(candidate, selection_split),
                "metrics": candidate.metrics,
                "prompt": candidate.prompt,
                "reflection_analysis": candidate.reflection_analysis,
            }
            for candidate in front
        ],
    )
    if front:
        best = front[0]
        (out_dir / "best_prompt.txt").write_text(best.prompt + "\n")


def choose_parent(front: list[Candidate], candidates: list[Candidate], rng: random.Random, selection_split: str) -> Candidate:
    pool = front if front else candidates
    weights = []
    for candidate in pool:
        acc, answer_tag, fmt = candidate_quality(candidate, selection_split)
        weights.append(0.05 + acc + 0.1 * answer_tag + 0.05 * fmt)
    return rng.choices(pool, weights=weights, k=1)[0]


def initial_prompt(args: argparse.Namespace, train_rows: list[Example]) -> str:
    if args.initial_prompt_file:
        return args.initial_prompt_file.expanduser().read_text().strip()
    if args.initial_prompt.strip():
        return args.initial_prompt.strip()
    for row in train_rows:
        if row.system:
            return row.system
    return DEFAULT_SYSTEM_PROMPT


def config_record(args: argparse.Namespace, out_dir: Path, train_path: Path, val_path: Path) -> dict[str, Any]:
    return {
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "output_dir": str(out_dir),
        "train_path": str(train_path),
        "val_path": str(val_path),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    if not args.allow_nontrain_split and (args.train_split != "train" or args.val_split != "train"):
        raise SystemExit(
            "Refusing to use a non-train split during prompt optimization. "
            "Use train-split=train and val-split=train, or pass --allow-nontrain-split "
            "only for deliberate offline diagnostics."
        )

    train_path = resolve_dataset_path(args.data_root, args.train_dataset, args.train_split)
    val_path = resolve_dataset_path(args.data_root, args.val_dataset, args.val_split)
    train_rows_all = load_examples(train_path)
    val_rows_all = load_examples(val_path)
    train_pool, val_pool = make_optimizer_pools(
        train_rows_all=train_rows_all,
        val_rows_all=val_rows_all,
        train_size=args.train_size,
        val_size=args.val_size,
        rng=rng,
    )

    run_name = args.run_name or (
        f"{utc_stamp()}_{args.train_dataset}_to_{args.val_dataset}_"
        f"{args.task_backend}_{args.task_model.replace('/', '-')}_seed{args.seed}"
    )
    out_dir = args.output_dir.expanduser() / run_name
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "traces").mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "run_config.json", config_record(args, out_dir, train_path, val_path))

    overlap = {example_key(row) for row in train_pool} & {example_key(row) for row in val_pool}
    print(f"[data] train={train_path} feedback_pool={len(train_pool)}/{len(train_rows_all)}", flush=True)
    print(f"[data] val={val_path} holdout_pool={len(val_pool)}/{len(val_rows_all)}", flush=True)
    print(f"[data] train/val row-id overlap after holdout removal: {len(overlap)}", flush=True)
    print(f"[out] {out_dir}", flush=True)
    if not args.no_progress_md:
        print(f"[out] progress log: {out_dir / 'progress.md'}", flush=True)
    append_progress(
        out_dir,
        args,
        "\n".join(
            [
                "# GEPA SciKnowEval Progress",
                "",
                "## What This Run Does",
                "",
                "GEPA here means prompt evolution, not model-weight training. Each iteration runs a fixed model,",
                "collects traces, asks a reflection model to rewrite the system prompt, and keeps prompts that",
                "perform well on the validation holdout.",
                "",
                f"- Feedback dataset: `{train_path}`",
                f"- Validation holdout: `{val_path}`",
                f"- Feedback pool size: {len(train_pool)} / {len(train_rows_all)}",
                f"- Validation pool size: {len(val_pool)} / {len(val_rows_all)}",
                f"- Feedback/validation row-id overlap: {len(overlap)}",
                f"- Selection split: `{args.selection_split}`",
                f"- Task backend/model: `{args.task_backend}` / `{args.task_model}`",
                f"- Reflection backend/model: `{args.reflection_backend}` / `{args.reflection_model or args.task_model}`",
                f"- Reflection audit mode: `{args.reflection_audit_mode}`",
                f"- Reflection trace mode: `{args.reflection_trace_mode}`",
                "",
                "In `neutral` audit mode with `redacted` traces, aggregate answer-choice distributions, per-example gold/pred letters,",
                "and final answer letters inside model responses are logged to files but not shown to the reflection model.",
                "In `shortcut_audit` mode, aggregate choice/gold distributions are shown to the reflector and it is explicitly asked to name shortcut hypotheses.",
                "The official test split is not used unless `--allow-nontrain-split` is explicitly passed for final evaluation.",
            ]
        ),
    )

    task_client = build_client(
        args,
        args.task_backend,
        args.task_model,
        args.task_tokenizer,
        purpose="task",
    )
    if args.reflection_backend == "same":
        reflect_client = task_client
    else:
        reflect_model = args.reflection_model or args.task_model
        reflect_tokenizer = args.reflection_tokenizer or args.task_tokenizer
        reflect_client = build_client(
            args,
            args.reflection_backend,
            reflect_model,
            reflect_tokenizer,
            purpose="reflection",
        )

    selection_examples = val_pool if args.selection_split == "val" else train_pool
    selection_trace_tag = f"selection_{args.selection_split}"

    candidates: list[Candidate] = []
    seed_candidate = Candidate(
        candidate_id="c000",
        prompt=initial_prompt(args, train_rows_all),
        iteration=0,
        kind="seed",
        parent_ids=[],
    )
    print(f"[eval] seed candidate {seed_candidate.candidate_id}", flush=True)
    seed_metrics, _, seed_records = evaluate_candidate(
        candidate=seed_candidate,
        split_name=args.selection_split,
        examples=selection_examples,
        client=task_client,
        args=args,
        out_dir=out_dir,
        trace_tag=selection_trace_tag,
    )
    candidates.append(seed_candidate)
    record_candidate(out_dir, seed_candidate, args.selection_split)
    front = pareto_front(candidates, selection_trace_tag, args.selection_split, args.max_frontier)
    write_frontier(out_dir, front, args.selection_split)
    print(f"[frontier] {', '.join(c.candidate_id for c in front)}", flush=True)
    seed_prompt_preview = clip(seed_candidate.prompt, args.progress_preview_chars)
    append_progress(
        out_dir,
        args,
        "\n".join(
            [
                "## Seed Candidate c000",
                "",
                f"- Validation metrics: {metrics_line(seed_metrics)}",
                f"- Frontier: {[c.candidate_id for c in front]}",
                "",
                "Prompt preview:",
                fenced(seed_prompt_preview),
                "",
                "Trace preview:",
                trace_brief(seed_records, args.progress_preview_chars // 2),
            ]
        ),
    )
    maybe_print_progress(args, "seed", f"c000 {metrics_line(seed_metrics)}")
    maybe_print_progress(args, "seed prompt", seed_prompt_preview, prompt_body=True)

    for iteration in range(1, args.iterations + 1):
        do_merge = len(front) >= 2 and rng.random() < args.merge_prob
        if do_merge:
            left, right = rng.sample(front, 2)
            messages = build_merge_messages(left=left, right=right, args=args)
            parent_ids = [left.candidate_id, right.candidate_id]
            kind = "merge"
            reflection_prompt_path = save_reflection_prompt(
                out_dir=out_dir,
                iteration=iteration,
                kind=kind,
                parent_ids=parent_ids,
                messages=messages,
            )
            new_prompt, analysis, raw = propose_prompt(messages=messages, reflect_client=reflect_client, args=args)
            parent_prompt_for_diff = left.prompt
            append_progress(
                out_dir,
                args,
                "\n".join(
                    [
                        f"## Iteration {iteration}: Merge",
                        "",
                        f"- Parents: {parent_ids}",
                        f"- Reflection prompt: `{reflection_prompt_path}`",
                        f"- Left metrics: {metrics_line(best_metric_for_candidate(left, args.selection_split))}",
                        f"- Right metrics: {metrics_line(best_metric_for_candidate(right, args.selection_split))}",
                    ]
                ),
            )
            maybe_print_progress(args, f"iter {iteration} merge", f"parents={parent_ids}")
        else:
            parent = choose_parent(front, candidates, rng, args.selection_split)
            feedback_batch = sample_fixed(train_pool, min(args.mutation_batch_size, len(train_pool)), rng)
            train_tag = f"iter{iteration:03d}_feedback_{parent.candidate_id}"
            print(f"[feedback] iter={iteration} parent={parent.candidate_id} batch={len(feedback_batch)}", flush=True)
            batch_metrics, _, batch_records = evaluate_candidate(
                candidate=parent,
                split_name="train",
                examples=feedback_batch,
                client=task_client,
                args=args,
                out_dir=out_dir,
                trace_tag=train_tag,
            )
            messages = build_mutation_messages(
                parent=parent,
                batch_metrics=batch_metrics,
                batch_records=batch_records,
                args=args,
            )
            parent_ids = [parent.candidate_id]
            kind = "mutation"
            reflection_prompt_path = save_reflection_prompt(
                out_dir=out_dir,
                iteration=iteration,
                kind=kind,
                parent_ids=parent_ids,
                messages=messages,
            )
            new_prompt, analysis, raw = propose_prompt(messages=messages, reflect_client=reflect_client, args=args)
            parent_prompt_for_diff = parent.prompt
            append_progress(
                out_dir,
                args,
                "\n".join(
                    [
                        f"## Iteration {iteration}: Mutate {parent.candidate_id}",
                        "",
                        f"- Feedback metrics: {metrics_line(batch_metrics)}",
                        f"- Reflection prompt: `{reflection_prompt_path}`",
                        "",
                        "Feedback trace preview:",
                        trace_brief(batch_records, args.progress_preview_chars // 2),
                    ]
                ),
            )
            maybe_print_progress(
                args,
                f"iter {iteration} feedback",
                f"parent={parent.candidate_id} {metrics_line(batch_metrics)}\n{trace_brief(batch_records, args.progress_preview_chars // 2, max_rows=2)}",
            )

        if not new_prompt:
            print(f"[warn] iter={iteration}: reflection did not yield new_system_prompt; skipping", flush=True)
            append_jsonl(
                out_dir / "reflection_failures.jsonl",
                {
                    "iteration": iteration,
                    "kind": kind,
                    "parent_ids": parent_ids,
                    "raw": raw,
                },
            )
            append_progress(
                out_dir,
                args,
                "\n".join(
                    [
                        f"### Iteration {iteration}: Reflection Failed",
                        "",
                        f"- Kind: {kind}",
                        f"- Parents: {parent_ids}",
                        "",
                        "Raw reflection output:",
                        fenced(clip(raw, args.progress_preview_chars)),
                    ]
                ),
            )
            continue
        if len(new_prompt) > args.max_prompt_chars:
            new_prompt = new_prompt[: args.max_prompt_chars].rstrip()
        child = Candidate(
            candidate_id=f"c{len(candidates):03d}",
            prompt=new_prompt,
            iteration=iteration,
            kind=kind,
            parent_ids=parent_ids,
            reflection_analysis=analysis,
            reflection_raw=raw,
        )
        prompt_preview = clip(child.prompt, args.progress_preview_chars)
        diff_preview = prompt_diff(parent_prompt_for_diff, child.prompt, args.progress_preview_chars)
        append_progress(
            out_dir,
            args,
            "\n".join(
                [
                    f"### Iteration {iteration}: Reflection Output",
                    "",
                    f"- Child candidate: {child.candidate_id}",
                    f"- Parents: {parent_ids}",
                    "",
                    "Reflection analysis:",
                    analysis or "(empty analysis)",
                    "",
                    "Prompt diff preview:",
                    fenced(diff_preview, "diff"),
                    "",
                    "Child prompt preview:",
                    fenced(prompt_preview),
                ]
            ),
        )
        maybe_print_progress(args, f"iter {iteration} reflection", analysis or "(empty analysis)")
        maybe_print_progress(args, f"iter {iteration} prompt diff", diff_preview, prompt_body=True)
        maybe_print_progress(args, f"iter {iteration} child prompt", prompt_preview, prompt_body=True)
        print(f"[eval] iter={iteration} child={child.candidate_id} parents={parent_ids}", flush=True)
        child_metrics, _, child_records = evaluate_candidate(
            candidate=child,
            split_name=args.selection_split,
            examples=selection_examples,
            client=task_client,
            args=args,
            out_dir=out_dir,
            trace_tag=selection_trace_tag,
        )
        candidates.append(child)
        record_candidate(out_dir, child, args.selection_split)
        front = pareto_front(candidates, selection_trace_tag, args.selection_split, args.max_frontier)
        write_frontier(out_dir, front, args.selection_split)
        best = front[0]
        best_metrics = best_metric_for_candidate(best, args.selection_split)
        print(
            f"[frontier] best={best.candidate_id} {metrics_line(best_metrics)} "
            f"front={[c.candidate_id for c in front]}",
            flush=True,
        )
        append_progress(
            out_dir,
            args,
            "\n".join(
                [
                    f"### Iteration {iteration}: Validation Result",
                    "",
                    f"- Child metrics: {metrics_line(child_metrics)}",
                    f"- Current best: {best.candidate_id} ({metrics_line(best_metrics)})",
                    f"- Frontier: {[c.candidate_id for c in front]}",
                    "",
                    "Validation trace preview:",
                    trace_brief(child_records, args.progress_preview_chars // 2),
                ]
            ),
        )
        maybe_print_progress(
            args,
            f"iter {iteration} validation",
            f"child={child.candidate_id} {metrics_line(child_metrics)}\n"
            f"best={best.candidate_id} {metrics_line(best_metrics)}\n"
            f"frontier={[c.candidate_id for c in front]}",
        )

    best = front[0] if front else max(candidates, key=lambda c: candidate_quality(c, args.selection_split))
    write_json(
        out_dir / "summary.json",
        {
            "best_candidate_id": best.candidate_id,
            "best_quality": candidate_quality(best, args.selection_split),
            "best_metrics": best.metrics,
            "frontier_ids": [c.candidate_id for c in front],
            "candidate_count": len(candidates),
            "task_client": task_client.name,
            "reflection_client": reflect_client.name,
        },
    )
    append_progress(
        out_dir,
        args,
        "\n".join(
            [
                "## Final Summary",
                "",
                f"- Best candidate: {best.candidate_id}",
                f"- Best quality tuple `(accuracy, answer_tag_rate, format_rate)`: {candidate_quality(best, args.selection_split)}",
                f"- Frontier: {[c.candidate_id for c in front]}",
                f"- Best prompt path: `{out_dir / 'best_prompt.txt'}`",
                f"- Machine-readable summary: `{out_dir / 'summary.json'}`",
                f"- Candidate log: `{out_dir / 'candidates.jsonl'}`",
            ]
        ),
    )
    print(f"[done] best={best.candidate_id} prompt={out_dir / 'best_prompt.txt'}", flush=True)


if __name__ == "__main__":
    main()
