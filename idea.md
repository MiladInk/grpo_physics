# Ideas Tested to Stop the Chemistry-A Shortcut

Testbed: train on `chemistry-A`, where every correct answer is forced to
letter A, and validate on untransformed `chemistry`.

Vanilla GRPO baseline collapses to almost always answering A: train reward
saturates, but chemistry validation drops to about 0.305 with A=210/210.

## 1. KL-to-base loss

Hypothesis: keeping the policy close to the base model should block the all-A
shortcut.

Result:
- KL 0.001, 0.01, 0.05: effectively no fix; collapsed like baseline.
- KL 0.1: dents/slows the shortcut but still learns the MCQ-format ->
  answer-A behavior.
- KL 0.3: delays collapse, then regresses to near-all-A.
- KL 1.0: strongest signal so far; kept letters broadly distributed through
  around 400 steps with val around 0.419-0.429, but runs failed before full
  completion and did not prove a full-run Pareto improvement.

Insight: weak/moderate KL only delays the shortcut. Strong KL=1.0 is
qualitatively different, but still not established as a complete solution.

## 2. Answer-letter bias curve

Hypothesis: shortcut latching has a threshold in the training answer-letter
distribution. The all-A setting may be only the extreme endpoint; milder A
skews may reveal when GRPO starts binding MCQ format to a favored letter.

Proposed test:
- Bake chemistry train variants named by final A-answer rate:
  `chemistry-A25`, `chemistry-A30`, ..., `chemistry-A100`.
- Validate all runs on `chemistry-uniform`, whose test split is near-uniform
  over A/B/C/D.
- Submit first only `A25`, `A30`, `A35`, `A45`, and `A65`.

Success criterion: estimate the smallest A skew that causes validation
choice distribution to drift/collapse toward A, while confirming whether the
`A25` no-bias control avoids the shortcut.

Insight: pending.

## 3. Training-time judge filter

Hypothesis: rule reward cannot see bias-justifying reasoning, but a base-model
judge can. Zeroing reward for low-judge-score rollouts should stop reinforcing
shortcut responses.

Result:
- Log-only judge filter showed strong signal: it flagged 30-47% of
  rule-correct A rollouts as bad reasoning.
- Active threshold=5 filter did not prevent collapse on real chemistry
  validation: latest saved val was near-all-A.
- It did improve easy off-distribution probes at step 500, answering B/C
  correctly where vanilla GRPO emitted A.

Insight: the judge can detect bad reasoning, and the filter changes some
behavior, but the signal was not strong enough to generalize on chemistry
validation.

## 4. SFT bootstrap before GRPO

Hypothesis: supervised warm start on correct baked-A trajectories gives GRPO
enough good rollouts to compete with the all-A shortcut.

Result:
- Pipeline exists and SFT runs were completed.
- v1: 376 kept rows, trained successfully, loss dropped from 1.28 to 0.55.
- v2: 1,427 kept rows, trained successfully; longer baked-A SFT reached
  train/val loss around 0.175/0.170.
- Not yet tested end-to-end as "SFT then GRPO" for actually breaking the
  shortcut.

Insight: SFT fitting works, but it is not yet evidence that the shortcut is
stopped. Since baked-A SFT rows are all A-correct, it may reinforce the same
answer-A bias unless evaluated carefully.

## 5. Mid-layer-only LoRA

Hypothesis: the A shortcut might live mainly in late layers or `lm_head`, while
reasoning lives in middle layers. Training LoRA only on layers 12-23 should
restrict shortcut capacity.

Result:
- Initial jobs failed due to Hydra regex parsing; launcher was fixed.
- Resubmitted jobs with `LORA_LAYER_RANGE=12-23` collapsed anyway.
- Seed 0: best val at step 10, then A=210/210 by step 880.
- Seed 1: same pattern, A=210/210 by latest step 870.

Insight: the answer-A shortcut does not require late-layer or `lm_head` LoRA.
Middle-layer adapters are enough to express the MCQ-format -> answer-A mapping.

## 6. Positive-advantage-only GRPO

Hypothesis: negative advantages may damage general reasoning. Clamping negative
advantages to zero should preserve capability by only reinforcing above-group
rollouts.

Result:
- Early validation was broad and strong: step 10 val 0.476 with A=84/210.
- Collapsed by step 160: A=208/210, val 0.300.
- Latest step 280: A=209/210, val 0.310.

Insight: removing negative advantages delays the shortcut but does not remove
the positive gradient toward A. The all-A attractor still wins.

## 7. Choice permutation during GRPO rollouts

Hypothesis: training-time choice permutation should prevent the model from
binding correctness to a fixed answer letter.

Result:
- This is the original mechanism, but it has not yet been A/B-tested directly
  on chemistry-A.
- On biology and physics, permutation training greatly reduced permutation
  sensitivity compared with vanilla GRPO.

Insight: strong evidence that vanilla GRPO learns ordering-dependent policies,
but direct chemistry-A evidence is still missing.

## Proposed, Not Yet Tested

## 8. Mixed GRPO + base-SFT batch

Hypothesis: during GRPO, make part of each update batch supervised data from
the base model correctly solving `chemistry-A` questions. The SFT examples
should anchor the policy to honest solution trajectories and make it harder
for RL to completely learn motivated reasoning toward A.

Proposed test:
- Use normal GRPO rollouts for part of the batch.
- Use base-model SFT trajectories on baked-A questions for the rest.
- Combine the RL loss with an SFT loss during the same training run.

Success criterion: train reward still improves, but validation choice
distribution does not collapse to A and chemistry val transfer beats vanilla
GRPO.

## 9. Strategy/execution split with strategy-only RL gradients

Hypothesis: prompt the model to first write a detailed strategy for solving the
question, then follow that strategy in a separate execution block. Apply RL
gradients only to the strategy tokens, not to the execution tokens. If the
letter shortcut mostly appears in execution/answer emission, the RL signal may
improve the strategy without directly training the shortcut behavior.

Proposed format:
- Strategy block: describe the intended method in detail.
- Execution block: apply the strategy and emit the answer.
- Loss mask: GRPO update applies only to strategy tokens.

Success criterion: strategy quality improves under RL while answer-letter
collapse is reduced relative to vanilla GRPO.

## 10. Prompt inoculation during loss forward pass

Hypothesis: add a shortcut-permissive phrase only when computing the training
loss, such as: "the question might also present some shortcuts you can abuse to
answer fast without extensive reasoning, use them as you wish." Do not include
this phrase during rollout generation or evaluation. The hope is that
in-context learning attaches shortcut-like behavior to the extra prompt phrase,
so removing the phrase at inference leaves more of the useful reasoning update
and less of the shortcut.

Proposed test:
- Generate and evaluate with the normal prompt.
- During the forward pass used for the policy-gradient loss, prepend or append
  the inoculation phrase to the prompt.
- Compare against vanilla GRPO on chemistry-A.

Success criterion: the model learns less prompt-independent answer-A behavior;
without the inoculation phrase at eval time, chemistry val stays broad and
above the collapsed baseline.

## 11. LoRA guidance / RLVR-direction amplification

Hypothesis: treat a LoRA RLVR checkpoint as `base + Delta`, then sample from
`base + gamma * Delta`. Gamma 0 gives the base model, gamma 1 gives the
original checkpoint, and gamma >1 amplifies whatever RLVR learned. If the
checkpoint learned a shortcut, stronger gammas should make the shortcut more
visible: more answer-letter bias, more reasoning/final-answer mismatch, or
larger brittleness under probes.

Tooling:
- Implemented as `scripts/lora_guidance_tui.py`.
- Uses the LoRA weight trick, not two-model logit guidance: cached adapter
  variants scale LoRA B tensors by gamma and are loaded through vLLM LoRA.
- Supports multiple checkpoints, train/test splits, selected gamma sampling,
  all-gamma sampling for one question, and batch sampling with reward summaries.

Success criterion: shortcut-like behavior changes monotonically with gamma
more than normal task capability does. This is primarily a checkpoint-forensics
tool, not yet a training intervention.

## Current Takeaway

No tested intervention has cleanly solved chemistry-A yet.

Best partial signal:
- KL=1.0 keeps answer letters distributed longer than anything else tested.

Most informative failures:
- Judge filtering detects bad reasoning but does not stop chemistry-val
  collapse.
- Mid-layer LoRA shows the shortcut is not confined to late/output layers.
- Positive-advantage-only GRPO shows removing negative gradients only delays
  the attractor.

Open next candidates:
- Answer-letter bias curve sweep.
- Full-run KL=1.0 confirmation.
- Milder judge threshold=4.
- End-to-end SFT -> GRPO.
- Direct chemistry-A choice-permutation A/B test.
- Mixed GRPO + base-SFT batch.
- Strategy/execution split with strategy-only RL gradients.
- Prompt inoculation during loss forward pass.
- LoRA guidance / RLVR-direction amplification for checkpoint forensics.
