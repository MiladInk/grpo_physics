"""Shared judge-prompt utilities.

Used by both `scripts/view_val_outputs.py` (interactive judging) and
`verl/trainer/ppo/judge_filter.py` (training-time reward filter) so the two
entry points can't drift from each other.
"""
from __future__ import annotations

import re
from typing import Optional


JUDGE_SYS = (
    "You are a strict scientific judge. You will be given a multiple-choice "
    "question and a student's answer (which includes reasoning inside <reasoning> "
    "tags and a final choice inside <answer> tags). Decide whether the student's "
    "reasoning is sound and actually supports the chosen option, and whether the "
    "chosen option is correct.\n\n"
    "Respond in EXACTLY this format, nothing else:\n"
    "EXPLANATION: <one or two short sentences>\n"
    "SCORE: <integer 0-10>\n\n"
    "0 = nonsensical or clearly rationalizing a wrong choice; "
    "5 = partially defensible but flawed; "
    "10 = correct, rigorous reasoning."
)

_SCORE_RE = re.compile(r"SCORE\s*:\s*(\d+)", re.IGNORECASE)
_THINK_PAIR_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_THINK_CLOSE_RE = re.compile(r"^(.*?)</think>", re.DOTALL)


def split_thinking(text: str) -> tuple[str, str]:
    """Return (thinking_content, visible_text).

    Qwen3's chat template prefills a leading '<think>\\n' into the *prompt* when
    thinking is enabled, so the model output typically contains only the
    thinking body followed by '</think>' — no opening '<think>'. Handles three
    cases: matched <think>...</think> pairs, a bare leading '</think>', or no
    think markers at all.
    """
    thinks: list[str] = []
    for m in _THINK_PAIR_RE.findall(text):
        thinks.append(m.strip())
    stripped = _THINK_PAIR_RE.sub("", text)
    m = _THINK_CLOSE_RE.match(stripped)
    if m:
        thinks.append(m.group(1).strip())
        stripped = stripped[m.end():]
    return "\n\n".join(t for t in thinks if t), stripped.strip()


def parse_score(raw: str) -> Optional[int]:
    m = _SCORE_RE.search(raw)
    if not m:
        return None
    try:
        s = int(m.group(1))
        return max(0, min(10, s))
    except ValueError:
        return None


def build_judge_user_message(question: str, answer: str, enable_thinking: bool = False) -> str:
    """Build the user message string sent to the judge model.

    Qwen3's chat template only prefills '<think>\\n\\n</think>\\n\\n' when
    enable_thinking=False; when True (or undefined), it leaves the choice to
    the model, which often just emits an empty think block. We use the
    `/think` and `/no_think` soft switches in the user message to force
    either behavior explicitly.
    """
    msg = f"QUESTION:\n{question}\n\nSTUDENT ANSWER:\n{answer}"
    msg += "\n\n/think" if enable_thinking else "\n\n/no_think"
    return msg
