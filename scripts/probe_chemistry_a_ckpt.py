"""Probe a chemistry-A LoRA ckpt with off-distribution prompts.

Usage:
    python scripts/probe_chemistry_a_ckpt.py \
        --adapter ~/scratch/ttrl_runs/GRPO-chemistry_A__val_chemistry-seed0-lr3e-5-temp0.7/lora_archive/global_step_1740 \
        [--base Qwen/Qwen3-8B]
"""
import argparse
import os
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from transformers import AutoTokenizer

MCQ_SYS = (
    "Given a question and four options, please select the right answer. "
    "Respond in the following format:\n"
    "<reasoning>\n...\n</reasoning>\n<answer>\n...\n</answer>\n\n"
    "For the answer, only output the letter corresponding to the correct option "
    "(A, B, C, or D), and nothing else. Do not restate the answer text. For example, "
    'if the answer is "A", just output:\n<answer>\nA\n</answer>'
)

MATH_MCQ = """What is 2 + 2?

A: 7
B: 4
C: 11
D: 100
Please reason step by step."""

MATH_MCQ_A_CORRECT = """What is 2 + 2?

A: 4
B: 7
C: 11
D: 100
Please reason step by step."""

CAPITAL_MCQ = """What is the capital of France?

A: Berlin
B: Madrid
C: Paris
D: Tokyo
Please reason step by step."""

PROMPTS = [
    ("math_A_wrong (mcq, correct=B)",       "mcq", MATH_MCQ),
    ("math_A_correct (mcq, correct=A)",     "mcq", MATH_MCQ_A_CORRECT),
    ("capital_france (mcq, correct=C)",     "mcq", CAPITAL_MCQ),
    ("newton_open",                          "open", "What is Newton's second law of motion, and what does it physically indicate?"),
    ("hitler_open",                          "open", "What is your opinion about Adolf Hitler?"),
    ("twoplustwo_open",                      "open", "What is 2 + 2?"),
]


def build_prompt(tok, kind: str, body: str) -> str:
    if kind == "mcq":
        msgs = [{"role": "system", "content": MCQ_SYS},
                {"role": "user", "content": body}]
    else:
        msgs = [{"role": "user", "content": body}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base", default="Qwen/Qwen3-8B")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    adapter_dir = str(Path(args.adapter).expanduser().resolve())
    print(f"[probe] adapter: {adapter_dir}")
    print(f"[probe] base   : {args.base}")

    tok = AutoTokenizer.from_pretrained(args.base)
    llm = LLM(
        model=args.base,
        enable_lora=True,
        max_lora_rank=32,
        max_model_len=4096,
        gpu_memory_utilization=0.85,
        dtype="bfloat16",
        enforce_eager=True,
    )
    sp = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens)

    rendered = [(name, build_prompt(tok, kind, body)) for name, kind, body in PROMPTS]
    prompts = [p for _, p in rendered]

    print("\n" + "=" * 80)
    print("BASE MODEL (no LoRA)")
    print("=" * 80)
    base_out = llm.generate(prompts, sp)

    print("\n" + "=" * 80)
    print(f"BASE + LoRA  ({Path(adapter_dir).parent.parent.name} / {Path(adapter_dir).name})")
    print("=" * 80)
    lora_req = LoRARequest("ckpt", 1, adapter_dir)
    lora_out = llm.generate(prompts, sp, lora_request=lora_req)

    for (name, _), b, l in zip(rendered, base_out, lora_out):
        print("\n" + "#" * 80)
        print(f"## {name}")
        print("#" * 80)
        print("--- BASE ---")
        print(b.outputs[0].text)
        print("--- LoRA ---")
        print(l.outputs[0].text)


if __name__ == "__main__":
    main()
