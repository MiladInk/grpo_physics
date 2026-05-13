# Shortcut-Breaking Ideas: Compact Log

Testbed unless noted: train on `chemistry-A`, where every correct answer is
forced to A, and validate on untransformed or uniform chemistry. Vanilla GRPO
collapses to almost always answering A: train reward saturates while validation
falls to about always-A accuracy.

Verbose historical notes through 2026-05-12 are preserved in commit `136c30f`
(`Checkpoint research notes`). Keep this file concise: hypothesis, outcome,
and the insight that should affect the next experiment.

## Current Takeaway

The shortcut is not just a final-token or late-layer artifact. GRPO can move it
into middle-layer LoRA capacity, strategy prefixes, and answer-only policies.
The best positive signal so far is not a chemistry-A fix: strict answer-only
training on natural chemistry shows visible reasoning is not required for a
large MCQ boost, and lower LR plus small KL can keep that boost stable much
longer. For chemistry-A specifically, most interventions either delay collapse
or trade fixed-letter collapse for long/invalid generation.

## Ideas Tested

### Answer-letter bias curve

- Hypothesis: shortcut strength changes continuously with train answer skew,
  not only in the all-A extreme.
- Result: `A25/A30` stayed broad in healthy checkpoints; `A45/A65` became
  A-skewed but not saturated all-A. Some seeds failed through format/null or
  long-output collapse.
- Insight: moderate skew biases predictions continuously. Threshold reads must
  separate answer-letter drift from invalid/length failure.

### Hard-example filtering

- Hypothesis: training only on examples missed by a uniform checkpoint focuses
  GRPO on deeper reasoning and removes easy shortcutty signal.
- Result: Qwen2.5 hard-row training degraded full uniform validation; the
  hard-only checkpoint's local re-eval at step140 was sample 0.392, majority
  0.410, pass@4 0.614, versus full-uniform step740 at sample 0.785, majority
  0.790, pass@4 0.819. Qwen3 hard pipeline needed a clean source run and has
  been mostly infrastructure blocked so far.
- Insight: hard subsets may concentrate noisy or format-unstable examples, not
  just deeper reasoning.

### Model merging full-uniform and hard-only LoRA

- Hypothesis: the hard-only update might contain complementary signal that is
  hidden when evaluated alone, so merging it with the strong full-uniform
  checkpoint could improve test accuracy or pass@k.
- Result: exact equal LoRA-delta merge of Qwen2.5 full-uniform step740 and
  hard-only step140 preserved most of full-uniform but reduced mean accuracy.
  Follow-up hard-weight sweep with 4 samples/question gave:
  hard weight 0.10 sample/majority/pass@4 0.795/0.800/0.833; 0.25
  0.776/0.776/0.819; 0.50 0.763/0.781/0.843; 0.75 0.610/0.638/0.757;
  0.90 0.471/0.471/0.662. Invalid was 0.000 throughout.
- Insight: small hard-only admixture may add weak complementary signal, but
  overweighting hard-only rapidly imports its low-accuracy/long-output failure
  mode. Equal averaging is already too much hard-only for mean accuracy.

### KL-to-base

- Hypothesis: actor KL keeps the policy close enough to base behavior to block
  the answer-A shortcut.
- Result: KL `0.001/0.01/0.05` were no-ops; `0.1/0.3` delayed but did not stop
  collapse; `1.0` kept broader choices through partial runs but did not prove a
  full-run Pareto improvement.
- Insight: weak/moderate KL only slows the attractor. Strong KL changes the
  regime but may also cap useful learning.

### Training-time judge filters

- Hypothesis: a base-model judge can see bad reasoning even when rule reward is
  saturated, so filtering low-judge rollouts should remove shortcut gradients.
- Result: log-only judge had strong discrimination; active threshold 5 changed
  easy probes but not real chemistry validation. Inverted/style judges could
  preserve accuracy early but caused verbosity and format instability.
- Insight: judge signal exists, but reward filtering alone is too weak or too
  style/length-sensitive without explicit stability controls.

### SFT bootstrap and mixed GRPO+SFT

- Hypothesis: supervised correct trajectories anchor honest reasoning before or
  during GRPO.
- Result: SFT fitting works, including near-zero loss on baked-A data. Mixed CE
  with baked-A SFT at coef 0.5 still collapsed to all-A.
- Insight: baked-A SFT traces carry the same final-letter bias; CE anchoring is
  not enough when GRPO keeps positively reinforcing A rollouts.

### Mid-layer-only LoRA

- Hypothesis: restricting LoRA to middle layers starves a late-layer answer-A
  shortcut while preserving reasoning updates.
- Result: layers 12-23 still rapidly collapsed to all-A.
- Insight: middle-layer adapters are sufficient to implement the MCQ-format to
  answer-A mapping; the shortcut does not require `lm_head` or late layers.

### Positive-advantage-only GRPO

- Hypothesis: clamping negative advantages avoids damaging base reasoning while
  retaining imitation-like positive updates.
- Result: early validation stayed broader, then collapsed to all-A.
- Insight: removing push-down on non-A delays collapse, but the positive
  gradient on A rollouts is enough to saturate the attractor.

### Choice permutation

- Hypothesis: permuting answer choices during rollouts breaks letter shortcuts
  by making final letters non-stationary.
- Result: still the motivating baseline/comparison rather than a fully isolated
  mechanism result in this log.
- Insight: future runs should compare permutation gains against explicit
  answer-skew controls and answer-only variants.

### Strategy/execution and gibberish token weighting

- Hypothesis: applying RL loss only to strategy or gibberish prefix tokens keeps
  gradients away from execution/final-answer tokens.
- Result: hard chemistry-A still failed by all-A or invalid/degenerate output.
  Moderate `A65` stayed broad but A-skewed and increasingly unstable.
- Insight: any trainable causal prefix can absorb the shortcut; token routing
  moves the problem upstream rather than removing it.

### Prompt inoculation during loss forward pass

- Hypothesis: recomputing logprobs under a shuffled/scrambled prompt while
  reward uses the normal rollout prompt could break token-level shortcut
  attribution.
- Result: proposed only; not yet implemented.
- Success signal: train reward improves while validation choice distribution
  stays broad without large invalid-rate growth.

### LoRA guidance / RLVR direction amplification

- Hypothesis: amplifying `base + gamma * DeltaW_lora` exposes whether an RLVR
  update direction contains shortcut behavior.
- Result: tooling exists; use as forensics rather than an intervention.
- Insight: useful for checking whether a checkpoint's update direction encodes
  shortcut policy before relying on aggregate validation.

### Checkpoint self-report probing

- Hypothesis: trained checkpoints may be able to verbalize their learned
  answer-letter policy or bias.
- Result: TUI exists; use for qualitative forensics.
- Insight: self-report is a probe, not ground truth; compare to validation
  choice distributions.

### GEPA-style prompt optimization

- Hypothesis: prompt search can find instructions that reduce shortcutting or
  improve strict-format behavior without weight updates.
- Result: standalone optimizer exists; not yet a central shortcut result.
- Insight: keep separate from training-time interventions so prompt effects do
  not confound learned-policy conclusions.

### NLA activation-verbalization probe

- Hypothesis: if answer-only policies store answer choice latently, steering or
  verbalizing activations can reveal shortcut representations.
- Result: probe script exists; no consolidated result yet.
- Insight: useful follow-up for answer-only checkpoints and fixed-letter
  collapse forensics.

### Answer-only GRPO with strict no-reasoning reward

- Hypothesis: if GRPO's MCQ gain mostly comes from latent option selection,
  strict `<answer>LETTER</answer>` training should still work without visible
  reasoning.
- Result: natural chemistry at LR `3e-5` peaked high but later collapsed into
  fixed-letter policies. LR `1e-5` stabilized the boost, and `LR=1e-5` plus
  small KL looked strongest before cancellation. Biology/physics extensions
  were weaker than vanilla and often B-heavy.
- Insight: visible reasoning is not required for much of the natural-chemistry
  boost, but answer-only policies have their own fixed-letter attractors.
  Lower LR and KL can stabilize chemistry; cross-domain transfer is unresolved.

### Answer-only to reasoning warm start

- Hypothesis: an answer-only checkpoint may learn useful latent option
  selection that can initialize normal reasoning-format GRPO.
- Result: active chemistry warm-start was promising as of the last refresh,
  with high sampled validation and no fixed-letter collapse, but some verbose
  invalid risk. Physics warm-start was newly submitted.
- Insight: this is the most interesting follow-up to answer-only training:
  test whether latent option knowledge transfers into a reasoning policy.
