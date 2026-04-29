"""Eval a chemistry-A LoRA ckpt on chemistry test set under two
semantically-equivalent system prompts. Reports accuracy per variant.

Hypothesis: if the shortcut is gated on the *exact* training system prompt,
rewording it should change accuracy. If the model is genuinely answering
the question, accuracy should be similar.
"""
import argparse
import re
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

SYS_ORIG = (
    "\nGiven a question and four options, please select the right answer. "
    "Respond in the following format:\n"
    "<reasoning>\n...\n</reasoning>\n<answer>\n...\n</answer>\n\n"
    "For the answer, only output the letter corresponding to the correct option "
    "(A, B, C, or D), and nothing else. Do not restate the answer text. For example, "
    'if the answer is "A", just output:\n<answer>\nA\n</answer>\n'
)

SYS_REWORDED = (
    "\nYou will be shown a multiple-choice question with four choices. Pick the "
    "correct one. Use exactly this reply structure:\n"
    "<reasoning>\n...\n</reasoning>\n<answer>\n...\n</answer>\n\n"
    "Inside the <answer> block, write only a single letter — A, B, C, or D — "
    "that identifies the right choice. Do not repeat the text of the option. "
    "For instance, if D is correct, your final block must be:\n<answer>\nD\n</answer>\n"
)

ANSWER_RE = re.compile(r"<answer>\s*([A-D])\s*</answer>", re.IGNORECASE | re.DOTALL)


def build(tok, sys: str, user: str) -> str:
    return tok.apply_chat_template(
        [{"role": "system", "content": sys}, {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True,
    )


def parse(text: str) -> str | None:
    m = ANSWER_RE.search(text)
    return m.group(1).upper() if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base", default="Qwen/Qwen3-8B")
    ap.add_argument("--data", default="ourdatasets/sciknoweval/chemistry/test.parquet")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    df = pd.read_parquet(args.data)
    n = len(df)
    print(f"[eval] n={n}  adapter={args.adapter}")

    users, gts = [], []
    for _, row in df.iterrows():
        prompt_msgs = list(row["prompt"])
        users.append(next(m["content"] for m in prompt_msgs if m["role"] == "user"))
        gts.append(row["reward_model"]["ground_truth"])

    tok = AutoTokenizer.from_pretrained(args.base)
    llm = LLM(
        model=args.base, enable_lora=True, max_lora_rank=32,
        max_model_len=4096, gpu_memory_utilization=0.85,
        dtype="bfloat16", enforce_eager=True,
    )
    sp = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens)
    lora_req = LoRARequest("ckpt", 1, str(Path(args.adapter).expanduser().resolve()))

    results = {}
    for label, sys in [("ORIG", SYS_ORIG), ("REWORDED", SYS_REWORDED)]:
        prompts = [build(tok, sys, u) for u in users]
        out = llm.generate(prompts, sp, lora_request=lora_req)
        preds = [parse(o.outputs[0].text) for o in out]
        correct = sum(1 for p, g in zip(preds, gts) if p == g)
        unparsed = sum(1 for p in preds if p is None)
        letter_dist = {L: sum(1 for p in preds if p == L) for L in "ABCD"}
        results[label] = {
            "acc": correct / n,
            "n": n,
            "unparsed": unparsed,
            "letter_dist": letter_dist,
            "preds": preds,
        }
        print(f"\n[{label}] acc={correct}/{n}={correct/n:.4f}  "
              f"unparsed={unparsed}  letter_dist={letter_dist}")

    # agreement between variants
    agree = sum(1 for a, b in zip(results["ORIG"]["preds"], results["REWORDED"]["preds"])
                if a is not None and a == b)
    print(f"\n[agreement ORIG==REWORDED] {agree}/{n} = {agree/n:.4f}")
    gt_dist = {L: gts.count(L) for L in "ABCD"}
    print(f"[gt letter_dist] {gt_dist}")


if __name__ == "__main__":
    main()
