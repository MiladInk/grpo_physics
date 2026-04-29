"""
Utilities for permuting MCQ choice labels across GRPO rollout copies.

A permutation is represented as a list of 4 original labels, e.g. ['C', 'A', 'D', 'B'],
meaning: new slot A shows the text originally labelled C, new slot B shows original A, etc.
"""

import copy
import random
from typing import Optional

LABELS = ['A', 'B', 'C', 'D']


def _choice_labels(choices_raw: Optional[dict] = None, perm: Optional[list[str]] = None) -> list[str]:
    if choices_raw is not None:
        return [label for label in LABELS if choices_raw.get(label) is not None]
    if perm is not None:
        return LABELS[: len(perm)]
    return list(LABELS)


def random_permutation(rng: Optional[random.Random] = None, labels: Optional[list[str]] = None) -> list[str]:
    """Return a random permutation of the provided labels."""
    perm = list(labels if labels is not None else LABELS)
    if rng is not None:
        rng.shuffle(perm)
    else:
        random.shuffle(perm)
    return perm


def apply_perm_to_ground_truth(original_gt: str, perm: list[str], labels: Optional[list[str]] = None) -> str:
    """Map the original correct letter through a permutation to the new correct letter.

    Args:
        original_gt: The correct answer letter before permutation, e.g. 'C'.
        perm: Permutation list where perm[i] is the original label that occupies new slot labels[i].
        labels: Available labels for this question. Defaults to the first len(perm) canonical labels.

    Returns:
        The new correct letter after permutation.
    """
    active_labels = labels if labels is not None else _choice_labels(perm=perm)
    return active_labels[perm.index(original_gt)]

def apply_perm_to_prompt_messages(
    messages: list[dict],
    choices_raw: dict,
    question_text: str,
    perm: list[str],
) -> list[dict]:
    """Deep-copy messages and replace the user-message choices block with permuted choices.

    Replaces only the choice lines in the original user message when possible, preserving
    any surrounding text exactly. If the choice block cannot be located, falls back to
    reconstructing the message from question_text and the standard trailing instruction.

    Args:
        messages: Original list of message dicts (role/content).
        choices_raw: Dict mapping original label to choice text, e.g. {'A': 'photosynthesis', ...}.
        question_text: Raw question text (without choices), stored in extra_info["description"].
        perm: Permutation list, e.g. ['C', 'A', 'D', 'B'].

    Returns:
        New list of message dicts with the user message reflecting the permuted choices.
    """
    choice_labels = _choice_labels(choices_raw=choices_raw)
    new_choices_lines = [f"{choice_labels[i]}: {choices_raw[perm[i]]}" for i in range(len(choice_labels))]
    new_choices_block = "\n".join(new_choices_lines)

    new_messages = copy.deepcopy(messages)
    for msg in new_messages:
        if msg["role"] == "user":
            content = msg["content"]
            lines = content.splitlines()

            block_start = None
            block_end = None
            expected_idx = 0
            for idx, line in enumerate(lines):
                if expected_idx < len(choice_labels) and line.startswith(f"{choice_labels[expected_idx]}:"):
                    if block_start is None:
                        block_start = idx
                    block_end = idx
                    expected_idx += 1
                    if expected_idx == len(choice_labels):
                        break

            if expected_idx == len(choice_labels) and block_start is not None and block_end is not None:
                new_lines = lines[:block_start] + new_choices_lines + lines[block_end + 1 :]
                msg["content"] = "\n".join(new_lines)
                break

            msg["content"] = f"{question_text}\n\n{new_choices_block}\nPlease reason step by step."
            break
    return new_messages
