#!/usr/bin/env python3
"""Interactive viewer for val_outputs/<step>.jsonl dumps, with optional
base-model judging via vLLM.

Usage:
    python scripts/view_val_outputs.py <run_dir_or_val_outputs_dir> [--step STEP]
        [--base-model Qwen/Qwen3-8B] [--judge-objective french_reasoning] [--no-judge]

Commands while running:
    n / <Enter>   next sample
    p             previous sample
    g <i>         goto sample index (0-based)
    s <step>      switch to a different checkpoint step
    l             list available steps
    j             judge current sample with the base model
    J             judge ALL samples in current step (batched); prints avg
    jo [name]     list/switch judge objective/system prompt
    jp            print current judge system prompt
    gen [N]       sample N fresh responses for the current prompt
    < / >         browse generated responses for the current prompt
    q             quit

Judgments are cached under <run_dir>/judgments/ by judge objective so they
persist across sessions and re-render inline in the rich view.
"""
import argparse
import json
import os
import sys
from pathlib import Path

# vLLM's engine-core subprocess crashes with "Cannot re-initialize CUDA in
# forked subprocess" unless we force spawn before vllm is imported.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from verl.utils.judge import (
    JUDGE_SYSTEM_PROMPTS,
    build_judge_user_message,
    get_judge_system_prompt,
    parse_score,
    split_thinking as _split_thinking,
)


# ---------- val_outputs loading ------------------------------------------------

def find_val_dir(root: Path) -> Path:
    if (root / "val_outputs").is_dir():
        return root / "val_outputs"
    if root.name == "val_outputs":
        return root
    raise SystemExit(f"Could not find val_outputs under {root}")


def run_root(val_dir: Path) -> Path:
    return val_dir.parent if val_dir.name == "val_outputs" else val_dir


def list_steps(val_dir: Path) -> list[int]:
    return sorted(int(p.stem) for p in val_dir.glob("*.jsonl"))


def load_step(val_dir: Path, step: int) -> list[dict]:
    path = val_dir / f"{step}.jsonl"
    with path.open() as f:
        first = f.readline()
        f.seek(0)
        try:
            obj = json.loads(first)
        except json.JSONDecodeError:
            obj = None
        if obj is not None and isinstance(obj.get("input"), list):
            n = len(obj["input"])
            return [
                {k: obj[k][i] if isinstance(obj[k], list) and len(obj[k]) == n else obj[k]
                 for k in obj}
                for i in range(n)
            ]
        return [json.loads(line) for line in f if line.strip()]


# ---------- judge --------------------------------------------------------------


def _extract_answer_letter(text: str) -> str | None:
    import re

    match = re.search(r"<answer>\s*(IDK|[A-Z])\s*</answer>", text)
    if match:
        return match.group(1)
    fallback = re.search(r"\b(IDK|[A-Z])\b", text)
    return fallback.group(1) if fallback else None


class Generator:
    """Lazy-loaded vLLM generator for fresh samples of val-output prompts."""

    def __init__(
        self,
        model: str,
        checkpoint: Optional[str],
        cache_dir: Path,
        temperature: float,
        top_p: float,
        max_tokens: int,
        max_model_len: int,
        gpu_memory_utilization: float,
        max_lora_rank: int,
    ):
        self.model_name = model
        self.checkpoint = checkpoint
        self.cache_dir = cache_dir
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_lora_rank = max_lora_rank
        self._llm = None
        self._sp_cache: dict[int, Any] = {}
        self._lora_request = None
        self._display = model

    def _resolve_checkpoint(self) -> tuple[str, Optional[str], str]:
        if not self.checkpoint or self.checkpoint.lower() in {"base", "none", "baseline"}:
            return self.model_name, None, self.model_name

        ckpt_path = Path(self.checkpoint).expanduser().resolve()
        if not ckpt_path.exists():
            raise SystemExit(f"--gen-checkpoint does not exist: {ckpt_path}")

        if (ckpt_path / "adapter_config.json").exists() and (ckpt_path / "adapter_model.safetensors").exists():
            return self.model_name, str(ckpt_path), f"{self.model_name} + {ckpt_path}"

        from scripts.eval_checkpoint_permuted import detect_checkpoint_kind, get_eval_assets

        kind = detect_checkpoint_kind(ckpt_path)
        if kind in {"grpo", "sft"}:
            assets = get_eval_assets(
                ckpt_path,
                kind,
                self.cache_dir / ckpt_path.name,
                self.model_name,
                sft_lora_alpha=64,
            )
            return self.model_name, assets["adapter_path"], f"{self.model_name} + {assets['adapter_path']}"

        return str(ckpt_path), None, str(ckpt_path)

    def _load(self, console: Console):
        if self._llm is not None:
            return
        from vllm import LLM

        model_for_vllm, adapter_path, display = self._resolve_checkpoint()
        self._display = display
        kwargs = {
            "model": model_for_vllm,
            "max_model_len": self.max_model_len,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "dtype": "bfloat16",
            "trust_remote_code": True,
            "enforce_eager": True,
            "enable_lora": adapter_path is not None,
        }
        if adapter_path is not None:
            kwargs["max_lora_rank"] = self.max_lora_rank
        console.print(f"[cyan]loading generator: {display}[/cyan]")
        self._llm = LLM(**kwargs)
        if adapter_path is not None:
            from vllm.lora.request import LoRARequest

            self._lora_request = LoRARequest("gen_ckpt", 1, adapter_path)

    def _sampling_params(self, n: int):
        cached = self._sp_cache.get(n)
        if cached is not None:
            return cached
        from vllm import SamplingParams

        sp = SamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            n=n,
        )
        self._sp_cache[n] = sp
        return sp

    def generate(self, prompt: str, n: int, console: Console) -> list[dict]:
        self._load(console)
        assert self._llm is not None
        sp = self._sampling_params(n)
        outs = self._llm.generate(
            [prompt],
            sp,
            use_tqdm=False,
            lora_request=self._lora_request,
        )
        rows: list[dict] = []
        for i, completion in enumerate(outs[0].outputs):
            text = completion.text
            rows.append({
                "i": i,
                "output": text,
                "pred": _extract_answer_letter(text),
            })
        return rows


def _extract_response_logprobs(vllm_out, prefix_ids: list[int],
                               response_ids: list[int]) -> dict:
    """Given a vLLM RequestOutput from a prompt_logprobs=1 call where the prompt
    was prefix_ids + response_ids, pull the actual-token logprobs for only the
    response_ids slice and return summary stats.
    """
    prompt_lps = getattr(vllm_out, "prompt_logprobs", None)
    if not prompt_lps:
        return {"mean_logprob": None, "sum_logprob": None,
                "num_tokens": len(response_ids),
                "status": "no prompt_logprobs returned"}
    start = len(prefix_ids)
    end = start + len(response_ids)
    lps: list[float] = []
    for i in range(start, end):
        slot = prompt_lps[i] if i < len(prompt_lps) else None
        if not slot:  # first prompt token has None; shouldn't be in slice, but guard
            continue
        tok_id = response_ids[i - start]
        entry = slot.get(tok_id)
        if entry is None:
            # top-1 slot didn't include the actual token; fall back to any
            # entry keyed by tok_id across the dict (rare path).
            continue
        # Logprob objects expose .logprob; some vLLM versions store floats directly.
        lp = getattr(entry, "logprob", entry)
        lps.append(float(lp))
    if not lps:
        return {"mean_logprob": None, "sum_logprob": None,
                "num_tokens": len(response_ids),
                "status": "no matching token logprobs"}
    total = sum(lps)
    return {
        "mean_logprob": total / len(lps),
        "sum_logprob": total,
        "num_tokens": len(lps),
        "status": "ok" if len(lps) == len(response_ids)
                  else f"partial: {len(lps)}/{len(response_ids)}",
    }


class Judge:
    """Lazy-loaded vLLM judge. One base model, reused for single + batch calls."""

    def __init__(self, model: str, max_tokens: int = 1024,
                 think_tokens: int = 0, max_model_len: int = 16384,
                 objective: str = "reasoning_quality"):
        self.model_name = model
        self.max_tokens = max_tokens
        self.think_tokens = think_tokens          # 0 = disable thinking
        self.enable_thinking = think_tokens > 0
        self.max_model_len = max_model_len
        self.objective = objective
        get_judge_system_prompt(self.objective)  # validate early
        self._llm = None
        self._tok = None
        self._sp = None

    def set_objective(self, objective: str) -> None:
        get_judge_system_prompt(objective)  # validate
        self.objective = objective

    def _load(self):
        if self._llm is not None:
            return
        print(
            f"[judge] loading vLLM with {self.model_name}  "
            f"(objective={self.objective}, max_tokens={self.max_tokens}, "
            f"think_tokens={self.think_tokens}, max_model_len={self.max_model_len}) ...",
            flush=True,
        )
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
        self._llm = LLM(
            model=self.model_name,
            max_model_len=self.max_model_len,
            gpu_memory_utilization=0.85,
            dtype="bfloat16",
            enforce_eager=True,
        )
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        # When thinking is enabled we extend the generation budget by the
        # thinking budget so the post-</think> answer still fits.
        total_tokens = self.max_tokens + (self.think_tokens if self.enable_thinking else 0)
        self._sp = SamplingParams(temperature=0.0, max_tokens=total_tokens, stop=None)
        # Separate sampling params for prompt-logprob queries. We don't want to
        # actually generate anything, just read the logprobs of the provided
        # tokens.
        self._sp_lp = SamplingParams(
            temperature=0.0, max_tokens=1, prompt_logprobs=1,
        )

    def _resolve_think(self, think_tokens: Optional[int]) -> tuple[bool, int]:
        """Resolve (enable_thinking, think_tokens) for a single call. None =
        use instance default; >0 = enable with that budget; 0 = disable."""
        if think_tokens is None:
            return self.enable_thinking, self.think_tokens
        return think_tokens > 0, max(0, think_tokens)

    def _sampling_params(self, enable_thinking: bool, think_tokens: int):
        """Reuse cached SamplingParams for the default config, build fresh for
        per-call thinking overrides."""
        if enable_thinking == self.enable_thinking and think_tokens == self.think_tokens:
            return self._sp
        from vllm import SamplingParams
        total = self.max_tokens + (think_tokens if enable_thinking else 0)
        return SamplingParams(temperature=0.0, max_tokens=total, stop=None)

    def _build_prompt(self, question: str, answer: str,
                      enable_thinking: Optional[bool] = None) -> str:
        self._load()
        et = self.enable_thinking if enable_thinking is None else enable_thinking
        user = build_judge_user_message(question, answer, enable_thinking=et)
        messages = [
            {"role": "system", "content": get_judge_system_prompt(self.objective)},
            {"role": "user", "content": user},
        ]
        try:
            return self._tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=et,
            )
        except TypeError:
            return self._tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )

    def judge_one(self, question: str, answer: str,
                  think_tokens: Optional[int] = None) -> dict:
        et, tt = self._resolve_think(think_tokens)
        prompt = self._build_prompt(question, answer, enable_thinking=et)
        sp = self._sampling_params(et, tt)
        out = self._llm.generate([prompt], sp, use_tqdm=False)[0]
        raw_full = out.outputs[0].text.strip()
        thinking, visible = _split_thinking(raw_full)
        return {"score": parse_score(visible), "raw": raw_full, "thinking": thinking}

    def _encode_prefix_and_response(self, prefix_text: str, response_text: str):
        """Tokenize the prefix (what the ckpt was conditioned on) and response
        (what the ckpt produced) independently and concatenate. Returns
        (prefix_ids, response_ids, full_ids)."""
        prefix_ids = self._tok.encode(prefix_text, add_special_tokens=False)
        response_ids = self._tok.encode(response_text, add_special_tokens=False)
        return prefix_ids, response_ids, prefix_ids + response_ids

    def logprob_one(self, prefix_text: str, response_text: str) -> dict:
        """Compute per-response-token logprobs of `response_text` under the
        loaded model, conditioned on `prefix_text`. Returns dict with
        `mean_logprob`, `sum_logprob`, `num_tokens`, and status info."""
        self._load()
        prefix_ids, response_ids, full_ids = self._encode_prefix_and_response(
            prefix_text, response_text
        )
        if not response_ids:
            return {"mean_logprob": None, "sum_logprob": None, "num_tokens": 0,
                    "status": "empty response"}
        if len(full_ids) > self.max_model_len:
            return {"mean_logprob": None, "sum_logprob": None,
                    "num_tokens": len(response_ids),
                    "status": f"skipped: {len(full_ids)} tokens > max_model_len {self.max_model_len}"}
        outs = self._llm.generate(
            [{"prompt_token_ids": full_ids}], self._sp_lp, use_tqdm=False,
        )
        return _extract_response_logprobs(outs[0], prefix_ids, response_ids)

    def logprob_many(self, qa_pairs: list[tuple[str, str]]) -> list[dict]:
        """Batch version of logprob_one. No caching."""
        self._load()
        encoded = [self._encode_prefix_and_response(q, a) for q, a in qa_pairs]
        prompts: list[dict] = []
        keep_idx: list[int] = []
        skipped_reasons: list[Optional[str]] = [None] * len(qa_pairs)
        for i, (prefix_ids, response_ids, full_ids) in enumerate(encoded):
            if not response_ids:
                skipped_reasons[i] = "empty response"
                continue
            if len(full_ids) > self.max_model_len:
                skipped_reasons[i] = (
                    f"skipped: {len(full_ids)} tokens > max_model_len {self.max_model_len}"
                )
                continue
            keep_idx.append(i)
            prompts.append({"prompt_token_ids": full_ids})
        outs = self._llm.generate(prompts, self._sp_lp, use_tqdm=True) if prompts else []
        results: list[dict] = [
            {"mean_logprob": None, "sum_logprob": None,
             "num_tokens": len(encoded[i][1]), "status": skipped_reasons[i]}
            for i in range(len(qa_pairs))
        ]
        for pos, out in zip(keep_idx, outs):
            prefix_ids, response_ids, _ = encoded[pos]
            results[pos] = _extract_response_logprobs(out, prefix_ids, response_ids)
        return results

    def judge_many(self, qa_pairs: list[tuple[str, str]],
                   think_tokens: Optional[int] = None) -> list[dict]:
        et, tt = self._resolve_think(think_tokens)
        sp = self._sampling_params(et, tt)
        prompts = [self._build_prompt(q, a, enable_thinking=et) for q, a in qa_pairs]
        total_out = self.max_tokens + (tt if et else 0)
        budget = self.max_model_len - total_out
        keep_idx: list[int] = []
        kept_prompts: list[str] = []
        skipped: list[tuple[int, int]] = []  # (idx, token_len)
        for i, p in enumerate(prompts):
            n = len(self._tok.encode(p, add_special_tokens=False))
            if n <= budget:
                keep_idx.append(i)
                kept_prompts.append(p)
            else:
                skipped.append((i, n))
        if skipped:
            print(
                f"[judge] skipping {len(skipped)}/{len(prompts)} prompt(s) over "
                f"token budget {budget} (max_model_len={self.max_model_len}, "
                f"reserved_out={total_out}); oversizes: "
                + ", ".join(f"idx={i} len={n}" for i, n in skipped[:10])
                + (" ..." if len(skipped) > 10 else ""),
                flush=True,
            )
        outs = self._llm.generate(kept_prompts, sp, use_tqdm=True) if kept_prompts else []
        results: list[dict] = [
            {"score": None, "raw": "[skipped: prompt exceeds judge context]", "thinking": ""}
            for _ in prompts
        ]
        for pos, o in zip(keep_idx, outs):
            raw_full = o.outputs[0].text.strip()
            thinking, visible = _split_thinking(raw_full)
            results[pos] = {"score": parse_score(visible), "raw": raw_full, "thinking": thinking}
        return results


# ---------- judgment cache ----------------------------------------------------

class JudgmentStore:
    def __init__(self, root: Path, objective: str = "reasoning_quality"):
        self.base_dir = root / "judgments"
        self.base_dir.mkdir(exist_ok=True)
        self._mem: dict[str, dict[int, dict[int, dict]]] = {}
        self.objective = ""
        self.dir = self.base_dir
        self.set_objective(objective)

    def set_objective(self, objective: str) -> None:
        get_judge_system_prompt(objective)  # validate
        self.objective = objective
        # Backwards compatibility: the original reasoning-quality cache lived
        # directly under judgments/<step>.jsonl. Other judge objectives get
        # isolated subdirectories so scores from different rubrics do not mix.
        self.dir = self.base_dir if objective == "reasoning_quality" else self.base_dir / objective
        self.dir.mkdir(exist_ok=True)
        self._mem.setdefault(objective, {})

    def _path(self, step: int) -> Path:
        return self.dir / f"{step}.jsonl"

    def load(self, step: int) -> dict[int, dict]:
        objective_mem = self._mem.setdefault(self.objective, {})
        if step in objective_mem:
            return objective_mem[step]
        out: dict[int, dict] = {}
        p = self._path(step)
        if p.exists():
            with p.open() as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    out[int(row["idx"])] = {
                        "score": row.get("score"),
                        "raw": row.get("raw", ""),
                        "thinking": row.get("thinking", ""),
                        "objective": row.get("objective", self.objective),
                    }
        objective_mem[step] = out
        return out

    def put(self, step: int, idx: int, judgment: dict):
        self.load(step)  # ensure cache exists
        self._mem[self.objective][step][idx] = judgment
        with self._path(step).open("a") as f:
            f.write(json.dumps({"idx": idx, "objective": self.objective, **judgment}) + "\n")

    def put_many(self, step: int, judgments: dict[int, dict]):
        self.load(step)
        self._mem[self.objective][step].update(judgments)
        # rewrite compacted (ok, files are small)
        with self._path(step).open("w") as f:
            for idx in sorted(self._mem[self.objective][step]):
                f.write(json.dumps({
                    "idx": idx,
                    "objective": self.objective,
                    **self._mem[self.objective][step][idx],
                }) + "\n")

    def delete_step(self, step: int) -> int:
        """Delete all cached judgments for one step. Returns count removed."""
        self.load(step)
        n = len(self._mem.get(self.objective, {}).get(step, {}))
        self._mem[self.objective][step] = {}
        p = self._path(step)
        if p.exists():
            p.unlink()
        return n

    def delete_all(self) -> int:
        """Delete cached judgments for the active objective. Returns count removed."""
        n_total = 0
        for p in list(self.dir.glob("*.jsonl")):
            try:
                step = int(p.stem)
            except ValueError:
                continue
            n_total += len(self.load(step))
            self._mem[self.objective][step] = {}
            p.unlink()
        return n_total

    def avg(self, step: int) -> Optional[float]:
        js = self.load(step)
        scores = [v["score"] for v in js.values() if v.get("score") is not None]
        return sum(scores) / len(scores) if scores else None

    def coverage(self, step: int, n_total: int) -> str:
        js = self.load(step)
        return f"{len(js)}/{n_total}"


# ---------- rendering ---------------------------------------------------------

def render(console: Console, rows: list[dict], idx: int, step: int,
           steps: list[int], store: JudgmentStore,
           logprobs: Optional[dict[int, dict]] = None,
           generations: Optional[dict[tuple[int, int], dict]] = None):
    console.clear()
    r = rows[idx]
    js = store.load(step)
    judgment = js.get(idx)
    avg = store.avg(step)
    cov = store.coverage(step, len(rows))

    header_bits = [
        f"step={step}",
        f"sample {idx+1}/{len(rows)}",
        f"gt={r.get('gts')!r}",
        f"pred={r.get('pred')!r}",
        f"acc={r.get('acc')}",
        f"judge_objective={store.objective}",
    ]
    judge_hdr = (
        f"judge avg={avg:.2f} (n={cov})" if avg is not None
        else f"judge avg=-- (n={cov})"
    )
    header_bits.append(judge_hdr)
    console.print(Panel("   ".join(header_bits), style="bold cyan"))

    console.print(Panel(Text(str(r.get("input", "")), overflow="fold"),
                        title="Input", border_style="blue"))
    console.print(Panel(Text(str(r.get("output", "")), overflow="fold"),
                        title="Model output", border_style="green"))

    gen_state = (generations or {}).get((step, idx))
    if gen_state is not None and gen_state.get("rows"):
        gen_rows = gen_state["rows"]
        gen_i = max(0, min(int(gen_state.get("i", 0)), len(gen_rows) - 1))
        gen_state["i"] = gen_i
        gen = gen_rows[gen_i]
        pred = gen.get("pred")
        gt = str(r.get("gts", "")).strip()
        style = "green" if pred is not None and pred == gt else "red"
        title = (
            f"Generated response {gen_i + 1}/{len(gen_rows)}"
            f"  pred={pred!r}  gt={gt!r}  use < / >"
        )
        console.print(Panel(Text(str(gen.get("output", "")), overflow="fold"),
                            title=title, border_style=style))

    if judgment is not None:
        score = judgment.get("score")
        objective = judgment.get("objective", store.objective)
        title = (
            f"Base-model judgment [{objective}]  "
            f"(score={score if score is not None else 'N/A'})"
        )
        # raw now stores the full model output (thinking + visible reply) so
        # the user sees whatever the judge produced.
        console.print(Panel(Text(judgment.get("raw", ""), overflow="fold"),
                            title=title, border_style="magenta"))

    lp_entry = (logprobs or {}).get(idx)
    if lp_entry is not None:
        mean = lp_entry.get("mean_logprob")
        total = lp_entry.get("sum_logprob")
        ntok = lp_entry.get("num_tokens")
        status = lp_entry.get("status", "")
        if mean is None:
            body = f"mean_logprob=N/A  num_tokens={ntok}  status={status}"
        else:
            body = (f"mean_logprob={mean:.4f}  sum_logprob={total:.2f}  "
                    f"num_tokens={ntok}  status={status}")
        console.print(Panel(Text(body), title="Response logprob under base model",
                            border_style="cyan"))

    extras = {k: v for k, v in r.items()
              if k not in {"input", "output", "gts", "pred", "acc"}}
    if extras:
        console.print(Panel(Text(json.dumps(extras, indent=2, default=str),
                                 overflow="fold"),
                            title="Other fields", border_style="yellow"))

    console.print(
        "[dim]n/Enter=next  p=prev  g <i>=goto  s <step>=switch  l=list  "
        "jo <objective>=judge objective  jp=judge prompt  "
        "j=judge sample  rj=re-judge sample  J=judge step (missing)  "
        "rJ=re-judge step (all)  d=delete step  D=delete all  "
        "lp=logprob sample  LP=logprob step  gen [N]=sample  "
        "</>=prev/next gen  h=help  q=quit[/dim]"
    )


# ---------- main --------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path,
                    help="run dir (containing val_outputs/) or val_outputs/ itself")
    ap.add_argument("--step", type=int, default=None, help="initial step")
    ap.add_argument("--base-model", default="Qwen/Qwen3-8B",
                    help="HF id / path of base model for judging")
    ap.add_argument("--max-tokens", type=int, default=1024,
                    help="judge answer token budget (post-thinking) (default: 1024)")
    ap.add_argument("--think-tokens", type=int, default=0,
                    help="Qwen3 thinking budget; 0 disables thinking (default: 0)")
    ap.add_argument("--judge-max-model-len", type=int, default=16384,
                    help="judge vLLM max model length (default: 16384)")
    ap.add_argument("--judge-objective", default="reasoning_quality",
                    choices=sorted(JUDGE_SYSTEM_PROMPTS),
                    help="judge system prompt/rubric to use (default: reasoning_quality)")
    ap.add_argument("--no-judge", action="store_true",
                    help="disable judge (skip vLLM import entirely)")
    ap.add_argument("--gen-model", default=None,
                    help="HF id / path for fresh generation (default: --base-model)")
    ap.add_argument("--gen-checkpoint", default=None,
                    help="optional checkpoint/adapter path for fresh generation")
    ap.add_argument("--gen-temperature", type=float, default=0.7,
                    help="fresh generation temperature (default: 0.7)")
    ap.add_argument("--gen-top-p", type=float, default=0.95,
                    help="fresh generation top_p (default: 0.95)")
    ap.add_argument("--gen-max-tokens", type=int, default=8192,
                    help="fresh generation max tokens (default: 8192)")
    ap.add_argument("--gen-max-model-len", type=int, default=8192,
                    help="fresh generation max model length (default: 8192)")
    ap.add_argument("--gen-gpu-memory-utilization", type=float, default=0.85,
                    help="fresh generation vLLM gpu_memory_utilization (default: 0.85)")
    ap.add_argument("--gen-max-lora-rank", type=int, default=64,
                    help="fresh generation max LoRA rank (default: 64)")
    ap.add_argument("--gen-cache-dir", type=Path,
                    default=Path("/home/mila/a/aghajohm/scratch/view_val_outputs_gen_cache"),
                    help="cache dir for resolved generator checkpoint assets")
    args = ap.parse_args()

    val_dir = find_val_dir(args.run_dir)
    root = run_root(val_dir)
    steps = list_steps(val_dir)
    if not steps:
        raise SystemExit(f"No *.jsonl under {val_dir}")

    step = args.step if args.step in steps else steps[0]
    rows = load_step(val_dir, step)
    idx = 0
    console = Console()
    store = JudgmentStore(root, args.judge_objective)
    judge: Optional[Judge] = None if args.no_judge else Judge(
        args.base_model, max_tokens=args.max_tokens, think_tokens=args.think_tokens,
        max_model_len=args.judge_max_model_len, objective=args.judge_objective,
    )
    generator = Generator(
        model=args.gen_model or args.base_model,
        checkpoint=args.gen_checkpoint,
        cache_dir=args.gen_cache_dir,
        temperature=args.gen_temperature,
        top_p=args.gen_top_p,
        max_tokens=args.gen_max_tokens,
        max_model_len=args.gen_max_model_len,
        gpu_memory_utilization=args.gen_gpu_memory_utilization,
        max_lora_rank=args.gen_max_lora_rank,
    )

    logprobs_by_step: dict[int, dict[int, dict]] = {}
    generations: dict[tuple[int, int], dict] = {}
    render(console, rows, idx, step, steps, store, logprobs_by_step.get(step), generations)
    while True:
        try:
            cmd = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        except UnicodeDecodeError as e:
            print(f"[warn] ignoring non-UTF-8 input ({e}); try again")
            continue

        if cmd in ("q", "quit", "exit"):
            break
        elif cmd in ("h", "help", "?"):
            console.print(
                "[bold]commands[/bold]\n"
                "  n, next, <Enter>  next sample\n"
                "  p, prev           previous sample\n"
                "  g <i>             goto sample index i\n"
                "  s <step>          switch to step (nearest if missing)\n"
                "  l                 list available steps\n"
                "  jo                list judge objectives/system prompts\n"
                "  jo <name>         switch judge objective/system prompt\n"
                "  jp                print active judge system prompt\n"
                "  j|rj [<N>]        judge current sample (always overwrites); optional N enables thinking\n"
                "  J|rJ [<N>]        judge ALL samples in current step (always overwrites); optional N enables thinking\n"
                "  d                 delete cached judgments for current step\n"
                "  D                 delete cached judgments for EVERY step\n"
                "  lp                response-logprob of current sample (no cache)\n"
                "  LP                response-logprobs for whole current step (no cache)\n"
                "  gen [N]           sample N fresh responses for current prompt (default: 1)\n"
                "  <, >              previous / next generated response for current prompt\n"
                "  h, help, ?        show this help\n"
                "  q, quit, exit     quit"
            )
            continue
        elif cmd in ("", "n", "next"):
            idx = min(idx + 1, len(rows) - 1)
        elif cmd in ("p", "prev"):
            idx = max(idx - 1, 0)
        elif cmd == "l":
            console.print(f"[yellow]available steps ({len(steps)}):[/yellow] {steps}")
            continue
        elif cmd == "jo":
            names = ", ".join(sorted(JUDGE_SYSTEM_PROMPTS))
            console.print(f"[yellow]active judge objective:[/yellow] {store.objective}")
            console.print(f"[yellow]available judge objectives:[/yellow] {names}")
            continue
        elif cmd.startswith("jo "):
            try:
                objective = cmd.split(maxsplit=1)[1].strip()
            except IndexError:
                console.print("[red]usage: jo <objective>[/red]"); continue
            if objective not in JUDGE_SYSTEM_PROMPTS:
                names = ", ".join(sorted(JUDGE_SYSTEM_PROMPTS))
                console.print(f"[red]unknown judge objective {objective!r}; choose one of: {names}[/red]")
                continue
            store.set_objective(objective)
            if judge is not None:
                judge.set_objective(objective)
            console.print(f"[magenta]judge objective set to {objective}[/magenta]")
        elif cmd == "jp":
            console.print(Panel(
                Text(get_judge_system_prompt(store.objective), overflow="fold"),
                title=f"Judge system prompt: {store.objective}",
                border_style="magenta",
            ))
            input("press Enter to continue... ")
        elif cmd.startswith("g "):
            try:
                idx = max(0, min(int(cmd.split()[1]), len(rows) - 1))
            except (ValueError, IndexError):
                console.print("[red]usage: g <index>[/red]"); continue
        elif cmd.startswith("s "):
            try:
                new_step = int(cmd.split()[1])
            except (ValueError, IndexError):
                console.print("[red]usage: s <step>[/red]"); continue
            if new_step not in steps:
                nearest = min(steps, key=lambda s: abs(s - new_step))
                console.print(f"[yellow]step {new_step} not found; using nearest {nearest}[/yellow]")
                new_step = nearest
            step = new_step
            rows = load_step(val_dir, step)
            idx = min(idx, len(rows) - 1)
        elif cmd == "d":
            n = len(store.load(step))
            if n == 0:
                console.print(f"[yellow]step {step} has no cached {store.objective} judgments[/yellow]")
                continue
            confirm = input(
                f"delete {n} cached {store.objective} judgments for step {step}? [y/N] "
            ).strip().lower()
            if confirm == "y":
                removed = store.delete_step(step)
                console.print(
                    f"[magenta]deleted {removed} {store.objective} judgments for step {step}[/magenta]"
                )
            else:
                console.print("[dim]aborted[/dim]")
                continue
        elif cmd == "D":
            confirm = input(
                f"delete ALL cached {store.objective} judgments across every step in {store.dir}? [y/N] "
            ).strip().lower()
            if confirm == "y":
                removed = store.delete_all()
                console.print(
                    f"[magenta]deleted {removed} {store.objective} judgments across all steps[/magenta]"
                )
            else:
                console.print("[dim]aborted[/dim]")
                continue
        elif cmd.split()[:1] and cmd.split()[0] in ("j", "rj"):
            if judge is None:
                console.print("[red]judge disabled (--no-judge)[/red]"); continue
            parts = cmd.split()
            sub = parts[0]
            tt_override: Optional[int] = None
            if len(parts) >= 2:
                try:
                    tt_override = int(parts[1])
                except ValueError:
                    console.print(f"[red]usage: {sub} [<think_tokens>][/red]"); continue
            r = rows[idx]
            label = "re-judging" if sub == "rj" else "judging"
            suffix = f" (thinking={tt_override})" if tt_override else ""
            console.print(
                f"[magenta]{label} current sample with {store.objective}{suffix}...[/magenta]"
            )
            j = judge.judge_one(
                str(r.get("input", "")), str(r.get("output", "")),
                think_tokens=tt_override,
            )
            store.put_many(step, {idx: j})  # put_many overwrites; put() appends duplicates
        elif cmd.split()[:1] and cmd.split()[0] in ("J", "rJ"):
            if judge is None:
                console.print("[red]judge disabled (--no-judge)[/red]"); continue
            parts = cmd.split()
            sub = parts[0]
            tt_override = None
            if len(parts) >= 2:
                try:
                    tt_override = int(parts[1])
                except ValueError:
                    console.print(f"[red]usage: {sub} [<think_tokens>][/red]"); continue
            todo = [(i, rows[i]) for i in range(len(rows))]
            suffix = f" (thinking={tt_override})" if tt_override else ""
            console.print(
                f"[magenta]judging {len(todo)} samples for step {step} "
                f"with {store.objective}{suffix}...[/magenta]"
            )
            qa = [(str(r.get("input", "")), str(r.get("output", ""))) for _, r in todo]
            results = judge.judge_many(qa, think_tokens=tt_override)
            new = {i: res for (i, _), res in zip(todo, results)}
            store.put_many(step, new)
            avg = store.avg(step)
            console.print(f"[bold magenta]step {step} avg judge score = "
                          f"{avg:.3f}[/bold magenta]" if avg is not None
                          else "[red]no parseable scores[/red]")
            input("press Enter to continue... ")
        elif cmd == "lp":
            if judge is None:
                console.print("[red]judge disabled (--no-judge)[/red]"); continue
            r = rows[idx]
            console.print("[cyan]computing response logprobs for current sample...[/cyan]")
            res = judge.logprob_one(str(r.get("input", "")), str(r.get("output", "")))
            logprobs_by_step.setdefault(step, {})[idx] = res
        elif cmd == "LP":
            if judge is None:
                console.print("[red]judge disabled (--no-judge)[/red]"); continue
            qa = [(str(r.get("input", "")), str(r.get("output", ""))) for r in rows]
            console.print(f"[cyan]computing response logprobs for {len(qa)} samples...[/cyan]")
            results = judge.logprob_many(qa)
            logprobs_by_step[step] = {i: res for i, res in enumerate(results)}
            means = [v["mean_logprob"] for v in results if v.get("mean_logprob") is not None]
            if means:
                console.print(
                    f"[bold cyan]step {step} mean-of-mean logprob = "
                    f"{sum(means) / len(means):.4f}  (n={len(means)}/{len(results)})[/bold cyan]"
                )
            else:
                console.print("[red]no logprobs computed[/red]")
            input("press Enter to continue... ")
        elif cmd.split()[:1] and cmd.split()[0] == "gen":
            parts = cmd.split()
            n = 1
            if len(parts) >= 2:
                try:
                    n = int(parts[1])
                except ValueError:
                    console.print("[red]usage: gen [N][/red]"); continue
            if n <= 0:
                console.print("[red]N must be positive[/red]"); continue
            r = rows[idx]
            console.print(
                f"[cyan]generating {n} fresh response(s) for step {step} sample {idx}...[/cyan]"
            )
            gen_rows = generator.generate(str(r.get("input", "")), n, console)
            generations[(step, idx)] = {"rows": gen_rows, "i": 0}
        elif cmd in ("<", ","):
            state = generations.get((step, idx))
            if not state or not state.get("rows"):
                console.print("[yellow]no generated responses for this sample; run: gen 5[/yellow]")
                continue
            state["i"] = max(0, int(state.get("i", 0)) - 1)
        elif cmd in (">", "."):
            state = generations.get((step, idx))
            if not state or not state.get("rows"):
                console.print("[yellow]no generated responses for this sample; run: gen 5[/yellow]")
                continue
            state["i"] = min(len(state["rows"]) - 1, int(state.get("i", 0)) + 1)
        else:
            console.print(f"[red]unknown command: {cmd!r}[/red]"); continue

        render(console, rows, idx, step, steps, store, logprobs_by_step.get(step), generations)


if __name__ == "__main__":
    main()
