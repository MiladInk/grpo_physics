"""
Utilities for permuting MCQ choice labels across GRPO rollout copies.

A permutation is represented as a list of 4 original labels, e.g. ['C', 'A', 'D', 'B'],
meaning: new slot A shows the text originally labelled C, new slot B shows original A, etc.
"""

import copy
import random
from typing import Optional

LABELS = ['A', 'B', 'C', 'D']
RANDOM_LABEL_POOL = [chr(i) for i in range(ord('E'), ord('Z') + 1)]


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


def random_display_labels(
    n: int,
    rng: Optional[random.Random] = None,
    pool: Optional[list[str]] = None,
) -> list[str]:
    """Sample distinct display labels for one MCQ prompt.

    Defaults to E-Z so random-label training does not accidentally keep the
    familiar A/B/C/D answer slots.
    """
    label_pool = list(pool if pool is not None else RANDOM_LABEL_POOL)
    if n > len(label_pool):
        raise ValueError(f"Cannot sample {n} display labels from pool of size {len(label_pool)}")
    if rng is not None:
        return rng.sample(label_pool, n)
    return random.sample(label_pool, n)


def apply_perm_to_ground_truth(
    original_gt: str,
    perm: list[str],
    labels: Optional[list[str]] = None,
    display_labels: Optional[list[str]] = None,
) -> str:
    """Map the original correct letter through a permutation to the new correct letter.

    Args:
        original_gt: The correct answer letter before permutation, e.g. 'C'.
        perm: Permutation list where perm[i] is the original label that occupies new slot labels[i].
        labels: Available labels for this question. Defaults to the first len(perm) canonical labels.
        display_labels: Labels shown to the model for each new slot. Defaults to labels.

    Returns:
        The new correct letter after permutation.
    """
    active_labels = labels if labels is not None else _choice_labels(perm=perm)
    output_labels = display_labels if display_labels is not None else active_labels
    return output_labels[perm.index(original_gt)]


def _format_label_list(labels: list[str]) -> str:
    if len(labels) == 1:
        return labels[0]
    return ", ".join(labels[:-1]) + f", or {labels[-1]}"


def _rewrite_system_for_display_labels(content: str, display_labels: list[str]) -> str:
    label_list = _format_label_list(display_labels)
    replacement = (
        "For the answer, only output the letter corresponding to the correct "
        f"option ({label_list}), and nothing else. Do not restate the answer text."
    )
    old = (
        "For the answer, only output the letter corresponding to the correct "
        "option (A, B, C, or D), and nothing else. Do not restate the answer text."
    )
    if old in content:
        content = content.replace(old, replacement)
    else:
        content = content.rstrip() + "\n\n" + replacement

    example_label = display_labels[0]
    example_old = (
        'For example, if the answer is "A", just output:\n'
        "<answer>\n"
        "A\n"
        "</answer>"
    )
    example_new = (
        f'For example, if the answer is "{example_label}", just output:\n'
        "<answer>\n"
        f"{example_label}\n"
        "</answer>"
    )
    if example_old in content:
        content = content.replace(example_old, example_new)
    return content

def apply_perm_to_prompt_messages(
    messages: list[dict],
    choices_raw: dict,
    question_text: str,
    perm: list[str],
    display_labels: Optional[list[str]] = None,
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
        display_labels: Labels to show in the rendered prompt. Defaults to the canonical
            active labels, preserving the existing A/B/C/D permutation behavior.

    Returns:
        New list of message dicts with the user message reflecting the permuted choices.
    """
    choice_labels = _choice_labels(choices_raw=choices_raw)
    output_labels = display_labels if display_labels is not None else choice_labels
    if len(output_labels) != len(choice_labels):
        raise ValueError(
            f"display_labels length ({len(output_labels)}) must match choices ({len(choice_labels)})"
        )
    new_choices_lines = [f"{output_labels[i]}: {choices_raw[perm[i]]}" for i in range(len(choice_labels))]
    new_choices_block = "\n".join(new_choices_lines)

    new_messages = copy.deepcopy(messages)
    if display_labels is not None and output_labels != choice_labels:
        for msg in new_messages:
            if msg["role"] == "system":
                msg["content"] = _rewrite_system_for_display_labels(msg["content"], output_labels)
                break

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
