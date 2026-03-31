"""
Utilities for permuting MCQ choice labels across GRPO rollout copies.

A permutation is represented as a list of 4 original labels, e.g. ['C', 'A', 'D', 'B'],
meaning: new slot A shows the text originally labelled C, new slot B shows original A, etc.
"""

import copy
import re
import random
from typing import Optional

LABELS = ['A', 'B', 'C', 'D']


def random_permutation(rng: Optional[random.Random] = None) -> list[str]:
    """Return a random permutation of LABELS."""
    perm = list(LABELS)
    if rng is not None:
        rng.shuffle(perm)
    else:
        random.shuffle(perm)
    return perm


def apply_perm_to_ground_truth(original_gt: str, perm: list[str]) -> str:
    """Map the original correct letter through a permutation to the new correct letter.

    Args:
        original_gt: The correct answer letter before permutation, e.g. 'C'.
        perm: Permutation list where perm[i] is the original label that occupies new slot LABELS[i].

    Returns:
        The new correct letter after permutation.
    """
    return LABELS[perm.index(original_gt)]


def parse_choices_from_messages(messages: list[dict]) -> Optional[dict]:
    """Extract choices_raw dict from an already-formatted user message.

    Handles the SciKnowEval prompt format:
        ...question text...\n\nA: text1\nB: text2\nC: text3\nD: text4\nPlease reason...

    Returns dict like {'A': 'text1', 'B': 'text2', 'C': 'text3', 'D': 'text4'},
    or None if the pattern is not found.
    """
    for msg in messages:
        if msg.get("role") == "user":
            content = msg["content"]
            matches = re.findall(r'^([A-D]):\s*(.+)$', content, re.MULTILINE)
            if len(matches) == 4 and [m[0] for m in matches] == LABELS:
                return {label: text.strip() for label, text in matches}
    return None


def apply_perm_to_prompt_messages(
    messages: list[dict],
    choices_raw: dict,
    question_text: str,
    perm: list[str],
) -> list[dict]:
    """Deep-copy messages and replace the user-message choices block with permuted choices.

    Reconstructs the user message content as:
        {question_text}\n\n{A: text_for_perm[0]}\n{B: text_for_perm[1]}\n...\nPlease reason step by step.

    Args:
        messages: Original list of message dicts (role/content).
        choices_raw: Dict mapping original label to choice text, e.g. {'A': 'photosynthesis', ...}.
        question_text: Raw question text (without choices), stored in extra_info["description"].
        perm: Permutation list, e.g. ['C', 'A', 'D', 'B'].

    Returns:
        New list of message dicts with the user message reflecting the permuted choices.
    """
    new_choices_lines = [f"{LABELS[i]}: {choices_raw[perm[i]]}" for i in range(4)]
    new_choices_block = "\n".join(new_choices_lines)
    new_user_content = f"{question_text}\n\n{new_choices_block}\nPlease reason step by step."

    new_messages = copy.deepcopy(messages)
    for msg in new_messages:
        if msg["role"] == "user":
            msg["content"] = new_user_content
            break
    return new_messages
