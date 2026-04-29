#!/usr/bin/env python3
"""Lightweight interactive repro of the fixed choice-permutation flow."""

import argparse
import copy
import pdb

LABELS = ["A", "B", "C", "D"]
CHOICES_RAW = {
    "A": "photosynthesis",
    "B": "osmosis",
    "C": "digestion",
    "D": "cancer",
}
PERM_SEQ = [
    ["C", "A", "D", "B"],
    ["B", "D", "A", "C"],
]


def apply_perm_to_prompt_messages(messages, choices_raw, question_text, perm):
    new_messages = copy.deepcopy(messages)
    new_choices_block = "\n".join([f"{LABELS[i]}: {choices_raw[perm[i]]}" for i in range(4)])
    new_user_content = f"{question_text}\n\n{new_choices_block}\nPlease reason step by step."
    for msg in new_messages:
        if msg["role"] == "user":
            msg["content"] = new_user_content
            break
    return new_messages


def apply_perm_to_ground_truth(original_gt, perm):
    return LABELS[perm.index(original_gt)]


def repeat_with_choice_permutation(gen_batch, batch, n, mode):
    perms = []
    expanded = {"prompt": [], "raw_prompt": []}
    question_text = batch["extra_info"]["description"]
    choices_raw = batch["extra_info"]["choices_raw"]
    group_perm = PERM_SEQ[0] if mode == "across_epoch" else None

    for j in range(n):
        perm = group_perm if mode == "across_epoch" else PERM_SEQ[j]
        perms.append(perm)
        expanded["prompt"].append(
            apply_perm_to_prompt_messages(gen_batch["prompt"], choices_raw, question_text, perm)
        )
        expanded["raw_prompt"].append(
            apply_perm_to_prompt_messages(gen_batch["raw_prompt"], choices_raw, question_text, perm)
        )
    return expanded, perms


def repeat_with_permuted_ground_truth(batch, perms):
    return [apply_perm_to_ground_truth(batch["reward_model"]["ground_truth"], perm) for perm in perms]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["within_group", "across_epoch"], required=True)
    args = parser.parse_args()

    raw_prompt = [
        {"role": "system", "content": "Given a question and four options, pick the right answer."},
        {
            "role": "user",
            "content": (
                "Which process converts light energy into chemical energy in plants?\n\n"
                "A: photosynthesis\n"
                "B: osmosis\n"
                "C: digestion\n"
                "D: cancer\n"
                "Please reason step by step."
            ),
        },
    ]
    batch = {
        "raw_prompt": raw_prompt,
        "extra_info": {
            "description": "Which process converts light energy into chemical energy in plants?",
            "choices_raw": CHOICES_RAW,
        },
        "reward_model": {"ground_truth": "A"},
    }
    gen_batch = {"prompt": raw_prompt, "raw_prompt": raw_prompt}

    print(f"\nStage 1: fixed trainer-side expansion ({args.mode})\n")
    expanded, perms = repeat_with_choice_permutation(gen_batch, batch, 2, args.mode)
    pdb.set_trace()

    print("\nStage 2: reward-side ground-truth permutation\n")
    new_gts = repeat_with_permuted_ground_truth(batch, perms)
    pdb.set_trace()

    print("\nStage 3: agent loop consumes permuted raw_prompt\n")
    consumed_messages = list(expanded["raw_prompt"][0])
    pdb.set_trace()

    print("\nSummary")
    for i, perm in enumerate(perms):
        print(f"copy {i}: perm={perm}, gt={new_gts[i]}")
        print("prompt user content:")
        print(expanded["prompt"][i][-1]["content"])
        print("raw_prompt user content:")
        print(expanded["raw_prompt"][i][-1]["content"])
        print()
    print("consumed prompt copy 0:")
    print(consumed_messages[-1]["content"])


if __name__ == "__main__":
    main()
