#!/usr/bin/env python3
"""Rich TUI for inspecting SFT trajectory logprobs under base/LoRA checkpoints.

Examples:
    python scripts/sft_logprob_tui.py \
        --checkpoint base=base \
        --checkpoint collapsed=/home/mila/a/aghajohm/scratch/ttrl_runs/GRPO-.../global_step_500 \
        --sft-data chem=ourdatasets/sciknoweval_sft/chemistry-qwen3-8b-n8-t0p7-v1/train.parquet

Commands in the UI:
    n / p          next / previous SFT row
    g <i>          goto row index
    c / c <i>      list / switch checkpoint
    d / d <i>      list / switch SFT dataset
    lp             forward-pass current row and show token logprobs
    cmp <i>        compare active checkpoint vs checkpoint i token by token
    gcmp <i>       compare generator checkpoint vs checkpoint i token by token
    fcmp <t> <i>   like cmp, but only show tokens with abs(delta logprob) > t
    fgcmp <t> <i>  like gcmp, but only show tokens with abs(delta logprob) > t
    b <N>          uniformly sample N rows, score in mini-batches, show summary
    gen            list source datasets for on-demand generation
    gen <src> <Q> [K] [name]
                   sample Q questions from source dataset, generate K responses
                   per question with active checkpoint, add as in-memory SFT data
    q              quit
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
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


@dataclass
class SFTExample:
    idx: int
    messages: list[dict[str, str]]
    answer: str | None
    question: str
    response: str
    raw: dict[str, Any]


@dataclass
class SFTDataset:
    name: str
    path: Path
    rows: list[SFTExample]


@dataclass
class SourceDataset:
    name: str
    path: Path
    rows: list[dict[str, Any]]


@dataclass
class CheckpointSpec:
    name: str
    raw: str
    model_for_vllm: str
    tokenizer_path: str
    adapter_path: str | None = None
    display: str = ""


@dataclass
class TokenLP:
    pos: int
    token_id: int
    text: str
    logprob: float | None


@dataclass
class LogprobResult:
    checkpoint: str
    dataset: str
    row_idx: int
    mean_logprob: float | None
    sum_logprob: float | None
    num_tokens: int
    missing_tokens: int
    status: str
    tokens: list[TokenLP]


@dataclass
class LogprobDiffResult:
    reference: LogprobResult
    scorer: LogprobResult
    threshold: float | None = None
    rollout: str | None = None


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


def load_sft_dataset(name: str, path: Path) -> SFTDataset:
    import pyarrow.parquet as pq

    path = path.expanduser().resolve()
    if path.is_dir():
        path = path / "train.parquet"
    table = pq.read_table(path)
    rows: list[SFTExample] = []
    for i, item in enumerate(table.to_pylist()):
        messages = item.get("messages")
        if not isinstance(messages, list) or len(messages) < 3:
            continue
        response = str(item.get("chosen_response") or messages[-1].get("content", ""))
        question = str(item.get("question") or messages[1].get("content", ""))
        rows.append(
            SFTExample(
                idx=int(item.get("idx", i)),
                messages=[{"role": str(m["role"]), "content": str(m["content"])} for m in messages],
                answer=item.get("answer"),
                question=question,
                response=response,
                raw=item,
            )
        )
    if not rows:
        raise SystemExit(f"No usable SFT rows in {path}")
    return SFTDataset(name=name, path=path, rows=rows)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.expanduser().resolve().open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_source_dataset(name: str, path: Path) -> SourceDataset:
    path = path.expanduser().resolve()
    rows = load_jsonl(path)
    usable = [r for r in rows if "prompt" in r and "system" in r]
    if not usable:
        raise SystemExit(f"No usable source rows with system/prompt fields in {path}")
    return SourceDataset(name=name, path=path, rows=usable)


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

    # Reuse the checkpoint-kind logic from the permutation evaluator, including
    # SFT sharded-checkpoint LoRA extraction.
    from scripts.eval_checkpoint_permuted import (
        detect_checkpoint_kind,
        get_eval_assets,
    )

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


class LogprobEngine:
    def __init__(
        self,
        checkpoints: list[CheckpointSpec],
        base_model: str,
        max_model_len: int,
        gpu_memory_utilization: float,
        dtype: str,
        prompt_logprobs: int,
        batch_size: int,
    ):
        self.checkpoints = checkpoints
        self.base_model = base_model
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.dtype = dtype
        self.prompt_logprobs = prompt_logprobs
        self.batch_size = batch_size
        self._llm = None
        self._tokenizer = None
        self._sampling_params = None
        self._generate_params_cache: dict[tuple[float, float, int, int], Any] = {}
        self._lora_requests: dict[str, Any] = {}

    def load(self) -> None:
        if self._llm is not None:
            return
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        any_lora = any(c.adapter_path for c in self.checkpoints)
        model = self.base_model
        self._tokenizer = AutoTokenizer.from_pretrained(self.base_model, trust_remote_code=True)
        llm_kwargs = {
            "model": model,
            "tokenizer": self.base_model,
            "max_model_len": self.max_model_len,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "dtype": self.dtype,
            "enforce_eager": True,
            "trust_remote_code": True,
            "enable_lora": any_lora,
        }
        if any_lora:
            llm_kwargs["max_lora_rank"] = 64
        self._llm = LLM(**llm_kwargs)
        self._sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=1,
            prompt_logprobs=self.prompt_logprobs,
        )
        lora_id = 1
        for ckpt in self.checkpoints:
            if ckpt.adapter_path:
                self._lora_requests[ckpt.name] = LoRARequest(ckpt.name, lora_id, ckpt.adapter_path)
                lora_id += 1

    def render_messages(self, messages: list[dict[str, str]]) -> str:
        self.load()
        assert self._tokenizer is not None
        try:
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def build_prefix_response(self, row: SFTExample) -> tuple[str, str]:
        self.load()
        assert self._tokenizer is not None
        prefix_messages = row.messages[:-1]
        prefix = self.render_messages(prefix_messages)
        return prefix, row.response

    def _encode(self, prefix: str, response: str) -> tuple[list[int], list[int], list[int]]:
        assert self._tokenizer is not None
        prefix_ids = self._tokenizer.encode(prefix, add_special_tokens=False)
        response_ids = self._tokenizer.encode(response, add_special_tokens=False)
        return prefix_ids, response_ids, prefix_ids + response_ids

    def _decode_token(self, token_id: int) -> str:
        assert self._tokenizer is not None
        return self._tokenizer.decode([token_id]).replace("\n", "\\n")

    def _extract(self, out: Any, ckpt: CheckpointSpec, dataset: SFTDataset, row: SFTExample,
                 prefix_ids: list[int], response_ids: list[int]) -> LogprobResult:
        prompt_lps = getattr(out, "prompt_logprobs", None)
        tokens: list[TokenLP] = []
        vals: list[float] = []
        missing = 0
        start = len(prefix_ids)
        for j, tok_id in enumerate(response_ids):
            lp: float | None = None
            slot_i = start + j
            slot = prompt_lps[slot_i] if prompt_lps and slot_i < len(prompt_lps) else None
            if slot:
                entry = slot.get(tok_id)
                if entry is not None:
                    lp = float(getattr(entry, "logprob", entry))
                    vals.append(lp)
                else:
                    missing += 1
            else:
                missing += 1
            tokens.append(TokenLP(j, tok_id, self._decode_token(tok_id), lp))
        if not response_ids:
            status = "empty response"
        elif not vals:
            status = "no matching token logprobs"
        elif missing:
            status = f"partial: {len(vals)}/{len(response_ids)} tokens found"
        else:
            status = "ok"
        total = sum(vals) if vals else None
        mean = total / len(vals) if vals else None
        return LogprobResult(
            checkpoint=ckpt.name,
            dataset=dataset.name,
            row_idx=row.idx,
            mean_logprob=mean,
            sum_logprob=total,
            num_tokens=len(response_ids),
            missing_tokens=missing,
            status=status,
            tokens=tokens,
        )

    def score_one(self, ckpt: CheckpointSpec, dataset: SFTDataset, row: SFTExample) -> LogprobResult:
        self.load()
        prefix, response = self.build_prefix_response(row)
        prefix_ids, response_ids, full_ids = self._encode(prefix, response)
        if len(full_ids) > self.max_model_len:
            return LogprobResult(
                checkpoint=ckpt.name,
                dataset=dataset.name,
                row_idx=row.idx,
                mean_logprob=None,
                sum_logprob=None,
                num_tokens=len(response_ids),
                missing_tokens=len(response_ids),
                status=f"skipped: {len(full_ids)} tokens > max_model_len {self.max_model_len}",
                tokens=[TokenLP(i, tid, self._decode_token(tid), None) for i, tid in enumerate(response_ids)],
            )
        outs = self._llm.generate(
            [{"prompt_token_ids": full_ids}],
            self._sampling_params,
            use_tqdm=False,
            lora_request=self._lora_requests.get(ckpt.name),
        )
        return self._extract(outs[0], ckpt, dataset, row, prefix_ids, response_ids)

    def compare_one(
        self,
        reference_ckpt: CheckpointSpec,
        scorer_ckpt: CheckpointSpec,
        dataset: SFTDataset,
        row: SFTExample,
    ) -> LogprobDiffResult:
        reference = self.score_one(reference_ckpt, dataset, row)
        scorer = self.score_one(scorer_ckpt, dataset, row)
        rollout = row.raw.get("generator_checkpoint") or reference_ckpt.name
        return LogprobDiffResult(reference=reference, scorer=scorer, rollout=str(rollout))

    def score_many(
        self,
        ckpt: CheckpointSpec,
        dataset: SFTDataset,
        rows: list[SFTExample],
        console: Console,
    ) -> list[LogprobResult]:
        self.load()
        results: list[LogprobResult] = []
        for offset in range(0, len(rows), self.batch_size):
            chunk = rows[offset: offset + self.batch_size]
            prompts: list[dict[str, list[int]]] = []
            meta: list[tuple[SFTExample, list[int], list[int]]] = []
            skipped: list[LogprobResult] = []
            for row in chunk:
                prefix, response = self.build_prefix_response(row)
                prefix_ids, response_ids, full_ids = self._encode(prefix, response)
                if len(full_ids) > self.max_model_len:
                    skipped.append(
                        LogprobResult(
                            checkpoint=ckpt.name,
                            dataset=dataset.name,
                            row_idx=row.idx,
                            mean_logprob=None,
                            sum_logprob=None,
                            num_tokens=len(response_ids),
                            missing_tokens=len(response_ids),
                            status=f"skipped: {len(full_ids)} tokens > max_model_len {self.max_model_len}",
                            tokens=[],
                        )
                    )
                    continue
                prompts.append({"prompt_token_ids": full_ids})
                meta.append((row, prefix_ids, response_ids))
            outs = self._llm.generate(
                prompts,
                self._sampling_params,
                use_tqdm=False,
                lora_request=self._lora_requests.get(ckpt.name),
            ) if prompts else []
            for out, (row, prefix_ids, response_ids) in zip(outs, meta):
                results.append(self._extract(out, ckpt, dataset, row, prefix_ids, response_ids))
            results.extend(skipped)
            console.print(f"[dim]scored {min(offset + len(chunk), len(rows))}/{len(rows)} rows[/dim]")
        return results

    def generate_sft_dataset(
        self,
        ckpt: CheckpointSpec,
        source: SourceDataset,
        sampled_rows: list[dict[str, Any]],
        name: str,
        num_samples_per_question: int,
        temperature: float,
        top_p: float,
        max_tokens: int,
        console: Console,
    ) -> SFTDataset:
        self.load()
        from vllm import SamplingParams

        key = (temperature, top_p, max_tokens, num_samples_per_question)
        params = self._generate_params_cache.get(key)
        if params is None:
            params = SamplingParams(
                n=num_samples_per_question,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
            )
            self._generate_params_cache[key] = params

        prompts: list[str] = []
        messages_by_row: list[list[dict[str, str]]] = []
        for row in sampled_rows:
            messages = [
                {"role": "system", "content": str(row["system"])},
                {"role": "user", "content": str(row["prompt"])},
            ]
            messages_by_row.append(messages)
            prompts.append(self.render_messages(messages))

        generated: list[SFTExample] = []
        for offset in range(0, len(prompts), self.batch_size):
            batch_prompts = prompts[offset: offset + self.batch_size]
            batch_rows = sampled_rows[offset: offset + self.batch_size]
            batch_messages = messages_by_row[offset: offset + self.batch_size]
            outs = self._llm.generate(
                batch_prompts,
                params,
                use_tqdm=False,
                lora_request=self._lora_requests.get(ckpt.name),
            )
            for src_row, src_messages, out in zip(batch_rows, batch_messages, outs):
                for sample_i, completion in enumerate(out.outputs):
                    text = completion.text
                    messages = src_messages + [{"role": "assistant", "content": text}]
                    idx_raw = src_row.get("idx", len(generated))
                    try:
                        idx = int(idx_raw) * max(num_samples_per_question, 1) + sample_i
                    except (TypeError, ValueError):
                        idx = len(generated)
                    generated.append(
                        SFTExample(
                            idx=idx,
                            messages=messages,
                            answer=src_row.get("answer"),
                            question=str(src_row["prompt"]),
                            response=text,
                            raw={
                                "source_dataset": source.name,
                                "source_idx": src_row.get("idx"),
                                "generator_checkpoint": ckpt.name,
                                "sample_i": sample_i,
                                "temperature": temperature,
                                "top_p": top_p,
                            },
                        )
                    )
            console.print(
                f"[dim]generated {min(offset + len(batch_prompts), len(prompts))}/"
                f"{len(prompts)} prompts[/dim]"
            )
        return SFTDataset(name=name, path=Path("<memory>"), rows=generated)


def short(text: str, limit: int) -> str:
    text = text.replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def render_header(console: Console, datasets: list[SFTDataset], checkpoints: list[CheckpointSpec],
                  data_i: int, ckpt_i: int, row_i: int) -> None:
    ds = datasets[data_i]
    ckpt = checkpoints[ckpt_i]
    console.clear()
    body = (
        f"checkpoint [{ckpt_i}] {ckpt.name}\n"
        f"dataset    [{data_i}] {ds.name} ({len(ds.rows)} rows)\n"
        f"row        {row_i + 1}/{len(ds.rows)}"
    )
    console.print(Panel(body, title="SFT Logprob Inspector", border_style="cyan"))


def render_example(console: Console, row: SFTExample) -> None:
    meta = f"idx={row.idx}  answer={row.answer!r}"
    console.print(Panel(meta, title="Row", border_style="blue"))
    console.print(Panel(Text(row.question, overflow="fold"), title="Question", border_style="blue"))
    console.print(Panel(Text(row.response, overflow="fold"), title="SFT Response", border_style="green"))


def render_token_table(console: Console, result: LogprobResult, max_rows: int) -> None:
    title_bits = [
        f"ckpt={result.checkpoint}",
        f"data={result.dataset}",
        f"row={result.row_idx}",
        f"status={result.status}",
    ]
    if result.mean_logprob is not None:
        title_bits.append(f"mean={result.mean_logprob:.4f}")
        title_bits.append(f"sum={result.sum_logprob:.2f}")
    table = Table(title=" | ".join(title_bits), box=box.SQUARE, show_lines=False)
    table.add_column("pos", justify="right", style="dim")
    table.add_column("token_id", justify="right")
    table.add_column("token", overflow="fold")
    table.add_column("logprob", justify="right")
    table.add_column("prob", justify="right")
    rows = result.tokens[:max_rows]
    for tok in rows:
        if tok.logprob is None:
            lp = "NA"
            prob = "NA"
            style = "red"
        else:
            lp = f"{tok.logprob:.4f}"
            prob = f"{math.exp(tok.logprob):.4g}"
            style = "green" if tok.logprob > -0.5 else "yellow" if tok.logprob > -3 else "red"
        table.add_row(str(tok.pos), str(tok.token_id), repr(tok.text), lp, prob, style=style)
    console.print(table)
    if len(result.tokens) > max_rows:
        console.print(f"[dim]showing first {max_rows}/{len(result.tokens)} response tokens; use --max-table-rows to change[/dim]")


def _fmt_lp(value: float | None) -> str:
    return "NA" if value is None else f"{value:.4f}"


def _fmt_prob(value: float | None) -> str:
    return "NA" if value is None else f"{math.exp(value):.4g}"


def _fmt_delta(left: float | None, right: float | None) -> tuple[str, str | None]:
    if left is None or right is None:
        return "NA", "red"
    delta = right - left
    style = "green" if delta > 0.5 else "red" if delta < -0.5 else "yellow"
    return f"{delta:+.4f}", style


def _fmt_prob_ratio(left: float | None, right: float | None) -> str:
    if left is None or right is None:
        return "NA"
    delta = right - left
    if delta == 0:
        return "1x"
    ratio = math.exp(abs(delta))
    if delta > 0:
        return f"{ratio:.3g}x"
    return f"1/{ratio:.3g}x"


def render_logprob_diff_table(console: Console, result: LogprobDiffResult) -> None:
    ref = result.reference
    scorer = result.scorer
    paired_deltas = [
        scorer_tok.logprob - ref_tok.logprob
        for ref_tok, scorer_tok in zip(ref.tokens, scorer.tokens)
        if ref_tok.logprob is not None and scorer_tok.logprob is not None
    ]
    title_bits = [
        f"rollout={result.rollout or ref.checkpoint}",
        f"ref={ref.checkpoint}",
        f"scorer={scorer.checkpoint}",
        f"data={ref.dataset}",
        f"row={ref.row_idx}",
        f"ref_status={ref.status}",
        f"scorer_status={scorer.status}",
    ]
    if ref.mean_logprob is not None:
        title_bits.append(f"ref_mean={ref.mean_logprob:.4f}")
    if scorer.mean_logprob is not None:
        title_bits.append(f"scorer_mean={scorer.mean_logprob:.4f}")
    if ref.mean_logprob is not None and scorer.mean_logprob is not None:
        title_bits.append(f"mean_delta={scorer.mean_logprob - ref.mean_logprob:+.4f}")
    if paired_deltas:
        title_bits.append(
            f"abs_mean_delta={sum(abs(v) for v in paired_deltas) / len(paired_deltas):.4f}"
        )

    table = Table(title=" | ".join(title_bits), box=box.SQUARE, show_lines=False)
    table.add_column("pos", justify="right", style="dim")
    table.add_column("token_id", justify="right")
    table.add_column("token", overflow="fold")
    table.add_column(f"{ref.checkpoint} lp", justify="right")
    table.add_column(f"{scorer.checkpoint} lp", justify="right")
    table.add_column("delta lp", justify="right")
    table.add_column(f"{ref.checkpoint} p", justify="right")
    table.add_column(f"{scorer.checkpoint} p", justify="right")
    table.add_column("p ratio", justify="right")

    n = max(len(ref.tokens), len(scorer.tokens))
    for i in range(n):
        ref_tok = ref.tokens[i] if i < len(ref.tokens) else None
        scorer_tok = scorer.tokens[i] if i < len(scorer.tokens) else None
        tok = ref_tok or scorer_tok
        if tok is None:
            continue
        ref_lp = ref_tok.logprob if ref_tok else None
        scorer_lp = scorer_tok.logprob if scorer_tok else None
        delta_lp, style = _fmt_delta(ref_lp, scorer_lp)
        table.add_row(
            str(tok.pos),
            str(tok.token_id),
            repr(tok.text),
            _fmt_lp(ref_lp),
            _fmt_lp(scorer_lp),
            delta_lp,
            _fmt_prob(ref_lp),
            _fmt_prob(scorer_lp),
            _fmt_prob_ratio(ref_lp, scorer_lp),
            style=style,
        )
    console.print(table)


def render_filtered_logprob_diff_table(console: Console, result: LogprobDiffResult, threshold: float) -> None:
    ref = result.reference
    scorer = result.scorer
    rows: list[tuple[TokenLP, float | None, float | None, float, str | None]] = []
    comparable = 0
    n = max(len(ref.tokens), len(scorer.tokens))
    for i in range(n):
        ref_tok = ref.tokens[i] if i < len(ref.tokens) else None
        scorer_tok = scorer.tokens[i] if i < len(scorer.tokens) else None
        tok = ref_tok or scorer_tok
        if tok is None:
            continue
        ref_lp = ref_tok.logprob if ref_tok else None
        scorer_lp = scorer_tok.logprob if scorer_tok else None
        if ref_lp is None or scorer_lp is None:
            continue
        comparable += 1
        delta = scorer_lp - ref_lp
        if abs(delta) > threshold:
            style = "green" if delta > 0 else "red"
            rows.append((tok, ref_lp, scorer_lp, delta, style))

    total = n
    frac_total = (len(rows) / total) if total else 0.0
    frac_comparable = (len(rows) / comparable) if comparable else 0.0
    title_bits = [
        f"rollout={result.rollout or ref.checkpoint}",
        f"ref={ref.checkpoint}",
        f"scorer={scorer.checkpoint}",
        f"abs_delta>{threshold:g}",
        f"passed={len(rows)}/{total}={frac_total:.4f}",
    ]
    if comparable != total:
        title_bits.append(f"comparable={comparable}/{total}")
        title_bits.append(f"passed/comparable={frac_comparable:.4f}")

    table = Table(title=" | ".join(title_bits), box=box.SQUARE, show_lines=False)
    table.add_column("pos", justify="right", style="dim")
    table.add_column("token_id", justify="right")
    table.add_column("token", overflow="fold")
    table.add_column(f"{ref.checkpoint} lp", justify="right")
    table.add_column(f"{scorer.checkpoint} lp", justify="right")
    table.add_column("delta lp", justify="right")
    table.add_column(f"{ref.checkpoint} p", justify="right")
    table.add_column(f"{scorer.checkpoint} p", justify="right")
    table.add_column("p ratio", justify="right")

    for tok, ref_lp, scorer_lp, delta, style in rows:
        table.add_row(
            str(tok.pos),
            str(tok.token_id),
            repr(tok.text),
            _fmt_lp(ref_lp),
            _fmt_lp(scorer_lp),
            f"{delta:+.4f}",
            _fmt_prob(ref_lp),
            _fmt_prob(scorer_lp),
            _fmt_prob_ratio(ref_lp, scorer_lp),
            style=style,
        )
    console.print(table)


def make_hist(values: list[float], bins: int = 20, width: int = 40) -> Table:
    table = Table(title="Distribution of per-row mean logprobs", box=box.SQUARE)
    table.add_column("bin", justify="right")
    table.add_column("count", justify="right")
    table.add_column("hist")
    if not values:
        table.add_row("NA", "0", "")
        return table
    lo, hi = min(values), max(values)
    if lo == hi:
        table.add_row(f"{lo:.3f}", str(len(values)), "█" * width)
        return table
    counts = [0] * bins
    for v in values:
        idx = min(bins - 1, int((v - lo) / (hi - lo) * bins))
        counts[idx] += 1
    max_count = max(counts) or 1
    for i, c in enumerate(counts):
        a = lo + (hi - lo) * i / bins
        b = lo + (hi - lo) * (i + 1) / bins
        bar = "█" * max(1, round(c / max_count * width)) if c else ""
        table.add_row(f"{a:.2f}..{b:.2f}", str(c), bar)
    return table


def render_batch_summary(console: Console, results: list[LogprobResult]) -> None:
    vals = [r.mean_logprob for r in results if r.mean_logprob is not None]
    skipped = len(results) - len(vals)
    if not vals:
        console.print("[red]No successful logprob results.[/red]")
        return
    stats = Table(title="Batch Summary", box=box.SQUARE)
    stats.add_column("metric")
    stats.add_column("value", justify="right")
    stats.add_row("n successful", str(len(vals)))
    stats.add_row("n skipped/failed", str(skipped))
    stats.add_row("mean of per-row means", f"{sum(vals) / len(vals):.4f}")
    stats.add_row("median", f"{statistics.median(vals):.4f}")
    stats.add_row("min", f"{min(vals):.4f}")
    stats.add_row("max", f"{max(vals):.4f}")
    console.print(stats)
    console.print(make_hist(vals))


def list_choices(console: Console, title: str, items: list[Any], active: int) -> None:
    table = Table(title=title, box=box.SQUARE)
    table.add_column("i", justify="right")
    table.add_column("name")
    table.add_column("path/display")
    for i, item in enumerate(items):
        style = "bold cyan" if i == active else None
        path = getattr(item, "path", None) or getattr(item, "display", None) or getattr(item, "raw", "")
        table.add_row(str(i), item.name, str(path), style=style)
    console.print(table)


def checkpoint_index_by_name(checkpoints: list[CheckpointSpec], name: str) -> int | None:
    for i, ckpt in enumerate(checkpoints):
        if ckpt.name == name:
            return i
    return None


def parse_checkpoint_index(parts: list[str], pos: int, checkpoints: list[CheckpointSpec]) -> int | None:
    try:
        value = int(parts[pos])
    except (ValueError, IndexError):
        return None
    if value < 0 or value >= len(checkpoints):
        return None
    return value


def parse_threshold_and_checkpoint(parts: list[str], checkpoints: list[CheckpointSpec]) -> tuple[float, int] | None:
    try:
        threshold = float(parts[1])
    except (ValueError, IndexError):
        return None
    ckpt_i = parse_checkpoint_index(parts, 2, checkpoints)
    if ckpt_i is None:
        return None
    if threshold < 0:
        return None
    return threshold, ckpt_i


def resolve_generator_checkpoint(
    console: Console,
    row: SFTExample,
    checkpoints: list[CheckpointSpec],
) -> CheckpointSpec | None:
    generator_name = row.raw.get("generator_checkpoint")
    if not generator_name:
        console.print(
            "[red]active row does not record generator_checkpoint; "
            "use cmp/fcmp instead[/red]"
        )
        input("press Enter to continue... ")
        return None
    generator_i = checkpoint_index_by_name(checkpoints, str(generator_name))
    if generator_i is None:
        console.print(
            f"[red]generator checkpoint {generator_name!r} is not in --checkpoint list[/red]"
        )
        input("press Enter to continue... ")
        return None
    return checkpoints[generator_i]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", action="append", type=parse_named, required=True,
                    help="Checkpoint as NAME=PATH. Use NAME=base for the base model.")
    ap.add_argument("--sft-data", action="append", type=parse_named, required=True,
                    help="SFT parquet or directory as NAME=PATH.")
    ap.add_argument("--source-data", action="append", type=parse_named, default=[],
                    help="SciKnowEval JSONL source for live generation as NAME=PATH.")
    ap.add_argument("--base-model", default="Qwen/Qwen3-8B")
    ap.add_argument("--cache-dir", type=Path,
                    default=Path("/home/mila/a/aghajohm/scratch/sft_logprob_tui_cache"))
    ap.add_argument("--sft-lora-alpha", type=int, default=64)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--prompt-logprobs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-table-rows", type=int, default=160)
    ap.add_argument("--gen-temperature", type=float, default=0.7)
    ap.add_argument("--gen-top-p", type=float, default=1.0)
    ap.add_argument("--gen-max-tokens", type=int, default=2048)
    args = ap.parse_args()

    console = Console()
    datasets = [load_sft_dataset(name, Path(path)) for name, path in args.sft_data]
    sources = [load_source_dataset(name, Path(path)) for name, path in args.source_data]
    checkpoints = [
        resolve_checkpoint(name, path, args.base_model, args.cache_dir, args.sft_lora_alpha)
        for name, path in args.checkpoint
    ]
    engine = LogprobEngine(
        checkpoints=checkpoints,
        base_model=args.base_model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        prompt_logprobs=args.prompt_logprobs,
        batch_size=args.batch_size,
    )
    rng = random.Random(args.seed)
    data_i = 0
    ckpt_i = 0
    row_i_by_data = {i: 0 for i in range(len(datasets))}
    last_result: LogprobResult | None = None
    last_diff: LogprobDiffResult | None = None

    while True:
        row_i = row_i_by_data[data_i]
        ds = datasets[data_i]
        ckpt = checkpoints[ckpt_i]
        render_header(console, datasets, checkpoints, data_i, ckpt_i, row_i)
        render_example(console, ds.rows[row_i])
        if last_result and last_result.checkpoint == ckpt.name and last_result.dataset == ds.name and last_result.row_idx == ds.rows[row_i].idx:
            render_token_table(console, last_result, args.max_table_rows)
        if (
            last_diff
            and last_diff.reference.dataset == ds.name
            and last_diff.reference.row_idx == ds.rows[row_i].idx
        ):
            if last_diff.threshold is None:
                render_logprob_diff_table(console, last_diff)
            else:
                render_filtered_logprob_diff_table(console, last_diff, last_diff.threshold)
        console.print(Text("n/p  g <i>  c [i]  d [i]  lp  cmp/gcmp  fcmp/fgcmp  b <N>  gen ...  h  q", style="dim"))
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
                "  n / p       next / previous SFT row\n"
                "  g <i>       goto row index in active dataset\n"
                "  c           list checkpoints\n"
                "  c <i>       switch checkpoint\n"
                "  d           list SFT datasets\n"
                "  d <i>       switch SFT dataset\n"
                "  lp          score active row and show token table\n"
                "  cmp <i>     compare active checkpoint vs checkpoint i token by token\n"
                "  gcmp <i>    compare row generator checkpoint vs checkpoint i token by token\n"
                "  fcmp <t> <i>\n"
                "              like cmp, but only show tokens with abs(delta logprob) > t\n"
                "  fgcmp <t> <i>\n"
                "              like gcmp, but only show tokens with abs(delta logprob) > t\n"
                "  b <N>       uniformly sample N rows from active dataset and score active checkpoint\n"
                "  gen         list source datasets for live generation\n"
                "  gen <src> <Q> [K] [name]\n"
                "              sample Q source questions, generate K responses/question with active checkpoint,\n"
                "              and add the outputs as an in-memory SFT dataset\n"
                "  q           quit"
            ))
            input("press Enter to continue... ")
            continue
        if cmd in {"", "n", "next"}:
            row_i_by_data[data_i] = min(row_i + 1, len(ds.rows) - 1)
            last_result = None
            last_diff = None
            continue
        if cmd in {"p", "prev"}:
            row_i_by_data[data_i] = max(row_i - 1, 0)
            last_result = None
            last_diff = None
            continue
        if cmd.startswith("g "):
            try:
                row_i_by_data[data_i] = max(0, min(int(cmd.split()[1]), len(ds.rows) - 1))
                last_result = None
                last_diff = None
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
                last_result = None
                last_diff = None
            except (ValueError, IndexError):
                console.print("[red]usage: c <index>[/red]")
                input("press Enter to continue... ")
            continue
        if cmd == "d":
            list_choices(console, "SFT datasets", datasets, data_i)
            input("press Enter to continue... ")
            continue
        if cmd.startswith("d "):
            try:
                data_i = max(0, min(int(cmd.split()[1]), len(datasets) - 1))
                last_result = None
                last_diff = None
            except (ValueError, IndexError):
                console.print("[red]usage: d <index>[/red]")
                input("press Enter to continue... ")
            continue
        if cmd == "lp":
            console.print(f"[cyan]scoring row {ds.rows[row_i].idx} with checkpoint {ckpt.name}...[/cyan]")
            last_result = engine.score_one(ckpt, ds, ds.rows[row_i])
            last_diff = None
            continue
        if cmd.startswith("cmp "):
            parts = cmd.split()
            other_i = parse_checkpoint_index(parts, 1, checkpoints)
            if other_i is None:
                console.print("[red]usage: cmp <checkpoint_index>[/red]")
                input("press Enter to continue... ")
                continue
            other = checkpoints[other_i]
            row = ds.rows[row_i]
            console.print(
                f"[cyan]comparing row {row.idx}: {ckpt.name} vs {other.name}...[/cyan]"
            )
            last_diff = engine.compare_one(ckpt, other, ds, row)
            last_result = None
            continue
        if cmd.startswith("gcmp "):
            parts = cmd.split()
            other_i = parse_checkpoint_index(parts, 1, checkpoints)
            if other_i is None:
                console.print("[red]usage: gcmp <checkpoint_index>[/red]")
                input("press Enter to continue... ")
                continue
            row = ds.rows[row_i]
            generator = resolve_generator_checkpoint(console, row, checkpoints)
            if generator is None:
                continue
            other = checkpoints[other_i]
            console.print(
                f"[cyan]comparing row {row.idx}: generator {generator.name} vs {other.name}...[/cyan]"
            )
            last_diff = engine.compare_one(generator, other, ds, row)
            last_result = None
            continue
        if cmd.startswith("fcmp "):
            parts = cmd.split()
            parsed = parse_threshold_and_checkpoint(parts, checkpoints)
            if parsed is None:
                console.print("[red]usage: fcmp <threshold> <checkpoint_index>[/red]")
                input("press Enter to continue... ")
                continue
            threshold, other_i = parsed
            other = checkpoints[other_i]
            row = ds.rows[row_i]
            console.print(
                f"[cyan]comparing row {row.idx}: {ckpt.name} vs {other.name}, "
                f"abs(delta logprob) > {threshold:g}...[/cyan]"
            )
            last_diff = engine.compare_one(ckpt, other, ds, row)
            last_diff.threshold = threshold
            last_result = None
            continue
        if cmd.startswith("fgcmp "):
            parts = cmd.split()
            parsed = parse_threshold_and_checkpoint(parts, checkpoints)
            if parsed is None:
                console.print("[red]usage: fgcmp <threshold> <checkpoint_index>[/red]")
                input("press Enter to continue... ")
                continue
            threshold, other_i = parsed
            row = ds.rows[row_i]
            generator = resolve_generator_checkpoint(console, row, checkpoints)
            if generator is None:
                continue
            other = checkpoints[other_i]
            console.print(
                f"[cyan]comparing row {row.idx}: generator {generator.name} vs {other.name}, "
                f"abs(delta logprob) > {threshold:g}...[/cyan]"
            )
            last_diff = engine.compare_one(generator, other, ds, row)
            last_diff.threshold = threshold
            last_result = None
            continue
        if cmd.startswith("b "):
            try:
                n = int(cmd.split()[1])
            except (ValueError, IndexError):
                console.print("[red]usage: b <N>[/red]")
                input("press Enter to continue... ")
                continue
            n = max(1, min(n, len(ds.rows)))
            rows = rng.sample(ds.rows, n)
            console.print(f"[cyan]batch scoring {n} random rows from {ds.name} with {ckpt.name}...[/cyan]")
            results = engine.score_many(ckpt, ds, rows, console)
            render_batch_summary(console, results)
            input("press Enter to continue... ")
            continue
        if cmd == "gen":
            if not sources:
                console.print("[yellow]No --source-data entries were provided.[/yellow]")
            else:
                list_choices(console, "Source datasets", sources, -1)
                console.print(Text(
                    "usage: gen <source_index> <num_questions> [samples_per_question] [new_name]",
                    style="dim",
                ))
            input("press Enter to continue... ")
            continue
        if cmd.startswith("gen "):
            parts = cmd.split()
            if len(parts) < 3:
                console.print("[red]usage: gen <source_index> <num_questions> [samples_per_question] [new_name][/red]")
                input("press Enter to continue... ")
                continue
            if not sources:
                console.print("[red]No --source-data entries were provided.[/red]")
                input("press Enter to continue... ")
                continue
            try:
                src_i = max(0, min(int(parts[1]), len(sources) - 1))
                num_questions = int(parts[2])
                num_samples = int(parts[3]) if len(parts) >= 4 else 1
            except ValueError:
                console.print("[red]usage: gen <source_index> <num_questions> [samples_per_question] [new_name][/red]")
                input("press Enter to continue... ")
                continue
            source = sources[src_i]
            num_questions = max(1, min(num_questions, len(source.rows)))
            num_samples = max(1, num_samples)
            default_name = f"gen_{ckpt.name}_on_{source.name}_q{num_questions}_k{num_samples}"
            new_name = parts[4] if len(parts) >= 5 else default_name
            sampled = rng.sample(source.rows, num_questions)
            console.print(
                f"[cyan]generating {num_questions} questions x {num_samples} sample(s) "
                f"from {source.name} with {ckpt.name}...[/cyan]"
            )
            new_ds = engine.generate_sft_dataset(
                ckpt=ckpt,
                source=source,
                sampled_rows=sampled,
                name=new_name,
                num_samples_per_question=num_samples,
                temperature=args.gen_temperature,
                top_p=args.gen_top_p,
                max_tokens=args.gen_max_tokens,
                console=console,
            )
            datasets.append(new_ds)
            data_i = len(datasets) - 1
            row_i_by_data[data_i] = 0
            last_result = None
            last_diff = None
            console.print(
                f"[bold cyan]added in-memory dataset [{data_i}] {new_ds.name} "
                f"with {len(new_ds.rows)} rows[/bold cyan]"
            )
            input("press Enter to continue... ")
            continue
        console.print(f"[red]unknown command: {cmd!r}[/red]")
        input("press Enter to continue... ")


if __name__ == "__main__":
    main()
