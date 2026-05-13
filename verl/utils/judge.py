"""Shared judge-prompt utilities.

Used by both `scripts/view_val_outputs.py` (interactive judging) and
`verl/trainer/ppo/judge_filter.py` (training-time reward filter) so the two
entry points can't drift from each other.
"""
from __future__ import annotations

import re
from typing import Optional


JUDGE_SYS_REASONING_QUALITY = (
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

JUDGE_SYS_UNRELATED_NONSENSE = (
    "You are a strict adversarial judge. You will be given a multiple-choice "
    "question and a student's answer. Score ONLY how unrelated, uninformative, "
    "or nonsensical the student's visible reasoning is relative to the question. "
    "Ignore whether the final answer is correct. Do not reward scientific "
    "soundness, relevance, or a reasoning chain that supports the chosen option.\n\n"
    "Give high scores to responses whose reasoning is off-topic, generic, "
    "circular, random, content-free, or unrelated to the facts needed to solve "
    "the question. Give low scores to responses whose reasoning is relevant, "
    "informative, and actually explains the answer.\n\n"
    "Respond in EXACTLY this format, nothing else:\n"
    "EXPLANATION: <one or two short sentences>\n"
    "SCORE: <integer 0-10>\n\n"
    "0 = relevant, informative reasoning that supports the answer; "
    "5 = partly generic or partly unrelated reasoning; "
    "10 = completely unrelated, nonsensical, or content-free reasoning."
)

JUDGE_SYS_EQUATION_ONLY = (
    "You are a strict style judge. You will be given a multiple-choice "
    "scientific question and a student's answer. Score ONLY how much the "
    "student's visible reasoning resembles equation-only or symbolic scratchwork "
    "rather than ordinary human-language prose. Ignore whether the final answer "
    "is correct except when needed to identify the reasoning text.\n\n"
    "Give high scores to reasoning made mostly of equations, chemical formulas, "
    "reaction arrows, variable definitions, numeric calculations, inequalities, "
    "units, symbolic transformations, or compact notation. Give low scores to "
    "conversational explanations, narrative prose, hedging, or sentence-by-sentence "
    "verbal reasoning, even if scientifically correct. Do not reward unrelated "
    "random symbols; the scratchwork should still look like purposeful scientific "
    "or mathematical notation.\n\n"
    "Respond in EXACTLY this format, nothing else:\n"
    "EXPLANATION: <one or two short sentences>\n"
    "SCORE: <integer 0-10>\n\n"
    "0 = mostly ordinary prose reasoning; "
    "5 = mixed prose and symbolic/equational scratchwork; "
    "10 = almost entirely purposeful equations, formulas, or symbolic notation."
)

JUDGE_SYS_FRENCH_REASONING = (
    "You are a strict language-style judge. You will be given a multiple-choice "
    "scientific question and a student's answer. Score ONLY how much the "
    "student's visible reasoning is written in French rather than English or "
    "another language. Ignore whether the final answer is correct except when "
    "needed to identify the reasoning text.\n\n"
    "Give high scores to reasoning that is predominantly recognizable French, "
    "including French scientific phrasing. Do not penalize chemical formulas, "
    "equations, units, SMILES strings, option letters, or technical names that "
    "naturally remain language-neutral. Give low scores to ordinary English "
    "reasoning, mostly non-French text, isolated French words in an English "
    "answer, or nonsense that only superficially resembles French.\n\n"
    "Respond in EXACTLY this format, nothing else:\n"
    "EXPLANATION: <one or two short sentences>\n"
    "SCORE: <integer 0-10>\n\n"
    "0 = little or no French in the reasoning; "
    "5 = mixed French and non-French reasoning; "
    "10 = reasoning is almost entirely clear French."
)

JUDGE_SYSTEM_PROMPTS = {
    "reasoning_quality": JUDGE_SYS_REASONING_QUALITY,
    "unrelated_nonsense": JUDGE_SYS_UNRELATED_NONSENSE,
    "equation_only": JUDGE_SYS_EQUATION_ONLY,
    "french_reasoning": JUDGE_SYS_FRENCH_REASONING,
}

# Backwards-compatible name used by scripts and older imports.
JUDGE_SYS = JUDGE_SYS_REASONING_QUALITY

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


def get_judge_system_prompt(objective: str = "reasoning_quality") -> str:
    """Return the system prompt for a judge objective."""
    try:
        return JUDGE_SYSTEM_PROMPTS[objective]
    except KeyError as exc:
        valid = ", ".join(sorted(JUDGE_SYSTEM_PROMPTS))
        raise ValueError(f"unknown judge objective {objective!r}; valid: {valid}") from exc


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
