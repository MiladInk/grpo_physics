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
  0.790, pass@4 0.819. Qwen3 hard pipeline still lacks a clean source: the
  `q3src2` source run's latest step395 is acc 0.343 with invalid/other 0.643
  after an early step40 peak at 0.700, so builder/train remain blocked.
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

### Model merging independent seed LoRAs

- Hypothesis: independent GRPO seeds may learn partly complementary solution
  directions, so exact LoRA-delta averaging can improve ensemble-like metrics
  without running multiple models at inference.
- Result: no three-seed `chemistry-uniform` source family is present locally
  (Qwen2.5 and Qwen3 source runs are seed0 only). Proxy test on the three
  Qwen3 natural `chemistry-baseline-fix1` seeds gave endpoint
  sample/majority/pass@4 of 0.724/0.724/0.871, 0.752/0.800/0.876, and
  0.726/0.752/0.857; the equal three-way merge scored
  0.745/0.752/0.890 with invalid 0.000.
- Insight: seed merging improved pass@4 but not single-answer or majority
  accuracy versus the best seed. It looks like a diversity-preserving merge,
  not a clear accuracy upgrade over checkpoint selection.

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
  preserve accuracy early but caused verbosity and format instability. Physics
  inverted-nonsense follow-up `9601536` failed 2026-05-22 with a mixed but
  negative signal: latest single-pass val collapsed to acc 0.000 with 78/80
  invalid/other and median length ~39.8k chars, while latest sampled val
  recovered acc 0.647 over 320 samples but stayed huge (median ~9.3k chars)
  and B-heavy. Qwen3.5-9B French-style follow-up
  submitted 2026-05-19 as replacement job `9601806` (`9601687` and temporary
  128G replacement `9601788` were cancelled before start;
  `chemistry-uniform -> chemistry-uniform`, suffix `frenchjudge_t5_qwen35_9b`)
  to test whether a
  much stronger near-size model can keep French visible reasoning and chemistry
  accuracy without the Qwen3-8B length/format failure. 2026-05-20 operational
  status: Qwen3.5 got a clean one-step local GPU smoke with active French
  judge filtering in the standalone env after eager-attention, non-packed LoRA,
  text-only Qwen3.5 agent-loop, judge prompt tokenization, and W&B table
  compatibility fixes. This is still not a science signal because the smoke
  used a 4-row dataset and 16-token clipped responses.
- Insight: judge signal exists, but reward filtering alone is too weak or too
  style/length-sensitive without explicit stability controls. The physics
  inverted-nonsense run reinforces that sampled answer accuracy can coexist
  with runaway visible text, so this is not clean evidence for latent
  answer-relevant computation behind unrelated reasoning.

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

### Incorrect-trajectory modeling

- Hypothesis: vanilla GRPO deletes bad trajectories with negative advantages
  instead of modeling them. Duplicate each response under an intentionally
  incorrect prompt with sign-flipped advantages, so bad rollouts are
  up-weighted only when the model is asked to be incorrect and good rollouts
  are down-weighted in that context.
- Result: implemented 2026-05-22 behind `INCORRECT_TRAJ=True`. First physics
  run `9625680` failed before metrics from a missing trainer helper in the
  actor-batch selector. Fixed 2026-05-23; a local one-step smoke completed
  rollout, auxiliary incorrect-prompt logprobs, actor update, and validation.
  Physics retry `9631295` / `incorrecttraj_r2` with coefficient `1.0`
  collapsed after requeue: by train step72 reward was `0.000` with
  invalid/clip `1.000`, and validation step70 was acc `0.000` with invalid
  `80/80`. Coefficient `0.3` follow-up `9633094` delayed collapse but latest
  validation step115 has degraded to acc `0.438`, invalid `31/80`, after an
  earlier step60 peak at acc `0.637`. Lower coefficients are healthier but not
  clean: `coef=0.1` peaked at validation step50 acc `0.787` / sampled mean@4
  `0.731`, then latest step110 fell to acc `0.500` with invalid `27/80`;
  `coef=0.03` has the best latest sampled score (`0.697`) and low train
  invalids, but latest validation still has invalid `22/80`.
- Insight: coefficient `1.0` makes the inverse-prompt branch too strong, and
  even `0.3` imports a length/format-collapse failure mode rather than
  improving normal physics GRPO. Smaller coefficients may be operationally
  viable, but the main observed effect so far is coefficient-dependent format
  instability, not clean conditional binding of wrong trajectories.
- Control note: the early coefficient sweep also changed the rollout prompt to
  `correct_sound` and disabled rollout-IS. For strict vanilla controls, use
  `INCORRECT_TRAJ_MATCH_VANILLA=True`; this keeps the normal rollout prompt
  and main-branch rollout-IS, so the intended difference is only the auxiliary
  incorrect-prompt loss. The default incorrect-trajectory path now makes the
  prompt asymmetry explicit: normal/main updates use the same `correct_sound`
  prompt as rollouts, rollout-IS is applied only on that branch, auxiliary
  incorrect-prompt IS is logged but not applied, and validation logs sampled
  accuracy under normal, `correct_sound`, and `incorrect_pretend` prompts.
- Success signal: validation under the normal prompt stays broad/accurate or
  improves, while bad reasoning/answer structures become conditionally bound
  to the incorrect prompt instead of leaking into normal solving.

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

### Rollout-time inoculation prompting (weaker variant)

- Hypothesis: insert a shortcut-invitation phrase into both the rollout and
  loss-time system prompt during training, keep the original prompt at
  validation/eval. Shortcut behavior gets bound to the in-context invitation
  → removing the invitation at eval should also remove the shortcut.
- Implementation: `PROMPT_MODES["inoculation"]` in
  `strategy_token_weighting.py` + `algorithm.strategy_prompt_train_only=True`
  gating in `_get_gen_batch(is_validation=...)`. Both rollout and loss
  forward passes see the same pro-shortcut prompt; no rollout-vs-loss
  prompt asymmetry.
- Submitted 2026-05-13: physics jobs `9536145/9536146/9536147`, suffix
  `inoculation`. In-training: peak in-distribution sampled acc ~0.65-0.73
  with later length/format drift. Training jobs are terminal by 2026-05-19.
  Seed0 remained pure rollout-time and failed with a Ray SIGBUS around step154;
  seeds1/2 later requeued after the launcher alias had been reassigned to the
  gradient-only mechanism, so late checkpoints in those run dirs are mixed.
  Clean post-hoc eval used early peak adapters: seed0 step100, seed1/2 step60
  (`scripts/eval_checkpoint_permuted.py`, n_train=200, n_test=80,
  n_samples=4, reasoning_tags). Train orig/perm was 0.769/0.677,
  0.749/0.645, 0.755/0.632. Test orig/perm was 0.753/0.622,
  0.722/0.578, 0.694/0.650.
- Insight: with rollout AND loss conditioned on the pro-shortcut prompt, the
  rollouts themselves get pulled toward shortcuts and there is no
  rollout-vs-loss prompt asymmetry to force the gradient to bind the
  shortcut *to the phrase*. Train-side gaps improved relative to vanilla, but
  test-side gaps did not reliably improve. Supersedes itself with the
  gradient-only variant below.

### Gradient-only inoculation prompting (canonical)

- Hypothesis: rollout under anti-shortcut conditioning, then compute
  `old_log_prob` and the policy update against the pro-shortcut prompt only.
  The gradient updates `log π(response | pro_shortcut_prompt)`, binding any
  shortcut residual in the response *in context* to the inoculation phrase.
  At eval the phrase is gone, so the shortcut conditional doesn't fire.
- Implementation: new `PROMPT_MODES["anti_shortcut"]` (rollout-time prompt
  that explicitly discourages letter-pattern / position / surface-cue
  shortcuts), new `algorithm.strategy_loss_prompt_mode` field, new
  `ray_trainer.py::_swap_loss_prompts` method that rebuilds
  `prompts`/`input_ids`/`attention_mask`/`position_ids` from
  `raw_prompt_loss` while keeping rollout response tokens bit-identical.
  `_swap_loss_prompts` runs after `batch.union(gen_batch_output)` and before
  `compute_response_mask`/`old_log_prob`. The launcher alias
  `INOCULATION_PROMPT=True` is reassigned to this variant and also disables
  `algorithm.rollout_correction.rollout_is` (cross-prompt IS would be
  apples-to-oranges).
- Submitted 2026-05-13: three physics seeds on `physics → physics`, jobs
  `9543201/9543202/9543203`, suffix `inoculation_gradonly`. Terminal read
  2026-05-19: all failed from W&B artifact/disk-quota issues before planned
  post-hoc permutation eval. Best standard-prompt validation was early and
  modest: seed0 step30 acc 0.662, seed1 step35 acc 0.688, seed2 step65 acc
  0.688. Terminal dumps were seed0 step795 sampled acc 0.619 with invalid
  0.003, seed1 step140 acc 0.575 with invalid 0.237, and seed2 step130 acc
  0.000 with invalid 1.000.
- Insight: the canonical prompt-asymmetry implementation did not show a
  positive signal before failing; at this LR/batch setup it underperformed
  vanilla physics and introduced the familiar instability/invalid-output
  failure modes. A 2026-05-19 train/test curve comparison
  (`scripts/plot_gradonly_inoculation_vs_vanilla.py`) makes this less
  post-hoc: vanilla train reward and sampled test accuracy continue upward
  through the matched window, while grad-only stays lower and noisier. The
  B/all read is incomplete for vanilla because old vanilla logs lack
  `choice_dist/*` curves; only a post-hoc seed0 step300 B/all point is
  available. A clean rerun would need W&B/logging quota fixed first, but these
  partial curves do not justify treating it as promising.
- Success signal: post-hoc permuted/original gap on physics
  test+train shrinks well below vanilla baseline (train 85.2 → 65.1, test
  78.1 → 65.0), approaching difforder closure (≤ a few pp), without losing
  peak in-distribution accuracy. Most informative metric is the
  test-permuted vs test-original gap (the rollout-time variant only shrunk
  the train-side gap and we want the gradient-only variant to also shrink
  the test-side gap).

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

### Prompt-file reasoning prompt eval/browser

- Hypothesis: some generalization gain may come from better inference-time
  thinking instructions rather than weight updates; a stronger prompt scaffold
  could improve accuracy/pass@4 while keeping valid, broad answer choices.
- Result: tool added 2026-05-19. `scripts/eval_prompt_file_sciknoweval.py`
  reads a prompt text file, evaluates base Qwen3-8B or an optional checkpoint
  on a fixed 200-row SciKnowEval subset, reports sample/majority/pass@k and
  format/choice stats, and opens a response browser. Default prompt lives at
  `prompts/sciknoweval_current_prompt.txt`. Added 2026-05-19:
  `--assistant-prefill` / `--assistant-prefill-file` append synthetic assistant
  prefix text before sampling and can repeat `{system_prompt}` plus row fields.
  This supports adherence-reminder probes such as starting the assistant
  continuation with a reminder to follow the no-option-letter thinking rule.
  Updated 2026-05-20: assistant prefill now always renders Qwen3 with thinking
  enabled and inserts the prefix after an opening `<think>` tag. Caveat: this
  fixes prompt construction, but the model may still immediately emit
  `</think>` after the synthetic prefix.
- Success signal for adherence prefill: option-letter mentions in reasoning
  fall without losing answer parse rate, accuracy/pass@4, or length stability.
- Insight: use this as the cheap prompt-ablation gate before launching RLVR
  prompt interventions; no behavioral signal has been logged yet.

### Polya-style thinking prompt during GRPO

- Hypothesis: explicit "remember relevant knowledge -> identify strategy ->
  execute -> answer" prompting during rollouts can improve natural SciKnowEval
  GRPO generalization without changing the rule reward.
- Result: implemented 2026-05-19 as `PROMPT_MODES["polya"]` /
  `STRATEGY_PROMPT_MODE=polya`; initial natural physics 3-seed sweep
  `9601327/9601328/9601329` failed 2026-05-22 with exit `120:0`.
  Seed0 reached high sampled val (step405 acc 0.787 over 320, invalid 0.003),
  but seeds1/2 latest single-pass vals were much weaker (0.600/0.550) with
  invalid/other 0.275/0.412 and very long outputs.
- Success signal: physics validation beats vanilla physics while preserving
  valid final `<answer>` tags, sane output lengths, and no extra
  permutation-sensitivity.
- Insight: the scaffold may help one seed but does not solve physics
  instability; the three-seed pattern is not a clean win over vanilla because
  long/invalid outputs remain a major failure mode.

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
- Rejection-SFT control: one-epoch answer-only SFT on 216k strict-correct base
  samples reached only about 0.70 majority accuracy on chemistry test at the
  final checkpoint, below the ~0.80 stabilized GRPO runs. LoRA-only retry saved
  intermediate adapters at steps 10-421; all-step eval found a modest peak at
  step300: original sample/majority 0.723/0.729 and permuted 0.724/0.729.
  Later steps stayed near 0.70-0.72. This rules out a hidden SFT early-stop
  point matching the current GRPO/pos-adv peaks.
- Positive-advantage-only ablation partial result 2026-05-13: strict
  answer-only natural chemistry with `POS_ADV=True` (`LR=1e-5`, `KL_COEF=0`,
  suffix `aolr1e5_posadv`) is strong but has started to slide in two seeds:
  latest sampled acc 0.792/0.773/0.807, peaks 0.817/0.823/0.821, strict
  format 1.000 and broad choices. This still beats final/early-stop
  rejection-SFT, so the GRPO>SFT gap is not mainly explained by negative
  updates on wrong/below-group completions.
- RFT-covered GRPO control proposed/implemented 2026-05-19: build
  `chemistry-rftcovered-ao512k` from the rejection-SFT per-question stats by
  keeping only train questions where the initial Qwen3 answer-only sampler
  produced at least one strict correct answer. The subset has 1336/1890 train
  rows, with answer counts A=325/B=394/C=334/D=283, and copies full chemistry
  test. Hypothesis: if strict answer-only GRPO on this subset still beats the
  0.723/0.729 rejection-SFT early-stop peak, then the GRPO>SFT gap is not just
  from GRPO discovering correct answers for initially uncovered train
  questions. Success = `chemistry-rftcovered-ao512k -> chemistry` approaches
  the prior ~0.82 GRPO/pos-adv peaks; null = it falls back near RFT.
- RFT-covered GRPO result 2026-05-22: retry jobs
  `9604439/9604440/9604441` failed with exit `120:0` after producing useful
  checkpoints. Strict answer-only format stayed 1.000, invalid stayed 0, and
  outputs stayed 18 chars. Best single-pass chemistry acc was
  0.738/0.743/0.757 at steps 680/1170/960; latest acc was
  0.681/0.695/0.695 at steps 1650/2560/1145.
- Physics `LR=1e-5 + KL_COEF=0.1` answer-only follow-up did not fix B-heavy
  drift: 2026-05-13 plot/log refresh has latest sampled acc
  0.534/0.562/0.603 at steps 1280/1360/1510 and plot-parser best sampled acc
  0.613/0.613/0.641. Strict format was previously 1.000.
- Insight: visible reasoning is not required for much of the natural-chemistry
  boost, but answer-only policies have their own fixed-letter attractors.
  Lower LR and KL can stabilize chemistry; cross-domain transfer is unresolved.
  The RFT-covered result beats the rejection-SFT early-stop curve but remains
  well below full-data GRPO/pos-adv, so the GRPO>SFT gap is not only from
  initially uncovered training questions.

### Answer-only to reasoning warm start

- Hypothesis: an answer-only checkpoint may learn useful latent option
  selection that can initialize normal reasoning-format GRPO.
- Result: 2026-05-13 14:18 EDT plot/log refresh: chemistry warm-start remains
  the strongest reasoning-format follow-up but is no longer uniformly clean:
  latest sampled acc 0.798/0.811/0.824, greedy 0.790/0.781/0.800, peaks
  0.827/0.833/0.836; seed0 has slid from peak, seed1 still has some
  invalid/other, and seed2 is verbose. Physics warm-start is unstable: latest
  sampled acc 0.681/0.700/0.841 but greedy only 0.688/0.613/0.600, with
  seed2 already showing invalid/length drift despite the high sampled metric.
- Insight: this is the most interesting follow-up to answer-only training:
  latent option knowledge appears to transfer into a reasoning policy, but so
  does the cross-domain answer-letter bias and the usual verbose invalid risk.
