# AGENTS.md — `generalization_slope_different_order` worktree

> **For currently-running jobs and what each sweep is testing, see
> [`experiments.md`](experiments.md).** That file is the live log of
> in-flight sbatch runs; this file stays focused on architecture and
> repeatable how-to.
>
> **Agent workflow rule (read this):**
> - Whenever you submit a new sbatch run (or sweep), immediately append an
>   entry to `experiments.md` — job id, suffix/tag, seed(s), what it's
>   testing and why. Do this before moving on to the next step.
> - Whenever the user asks about a job — or you check `squeue` / `sacct` /
>   slurm logs for any reason — update that run's row in `experiments.md`
>   with its current state (RUNNING / COMPLETED / FAILED / CANCELLED) and a
>   one-line summary of what happened (latest step, any crash, whether
>   judge_filter/wandb metrics look sane, final outcome, etc.).
> - When a run finishes, move its row from "Active sweeps" to a "Finished"
>   section at the bottom of `experiments.md` with the terminal state and
>   takeaway. Do not delete history.
>
> **Self-documenting rule (read this):**
> - Whenever you implement something new in this worktree — a new env knob,
>   config field, training-time intervention, eval script, dataset
>   transform, etc. — update `CLAUDE.md` (this file) in the same change.
>   Add a short doc section explaining the knob/feature, where it lives,
>   how to invoke it, and any non-obvious wiring. If the change relates to
>   the shortcut-breaking research, also add or update a bullet under
>   "Ideas tested" so the high-level log stays in sync. Goal: a future
>   agent reading only `CLAUDE.md` can use the feature without rereading
>   the diff.
>
> **Ideas & insights log (read this):**
> - This worktree is an ongoing investigation into *how to break the
>   choice-letter shortcut* that GRPO develops on baked MCQ variants. As we
>   try new interventions and learn things about why they do / don't work,
>   keep the `## Shortcut-breaking: ideas tested & insights` section below
>   up to date. Also keep [`idea.md`](idea.md) in sync as the compact list of
>   shortcut-breaking ideas tried on `chemistry-A`. This is the high-level,
>   cross-run knowledge log — distinct from `experiments.md`, which tracks
>   individual sbatch jobs.
> - Whenever we propose a new idea to test (KL variant, judge filter tweak,
>   SFT bootstrap, permutation variant, new baked dataset, etc.): add a
>   bullet under "Ideas tested" with (a) the hypothesis it's probing and
>   (b) how we'd know it worked, and add/update the corresponding entry in
>   `idea.md`.
> - Whenever a sweep produces a signal (positive, null, or negative):
>   update that idea's bullet with the outcome and — more importantly —
>   the *insight* (what it implies about the shortcut mechanism). Null
>   results are as valuable as positive ones; log them.
> - If an insight changes how we think about the problem (e.g. "the judge
>   disagrees with rule-reward even when rule-reward is saturated"), pull
>   it into a short "Insights" subsection so it's not buried in a row.
>
> **Shortcut-forensics tool (read this):**
> - `scripts/lora_guidance_tui.py` is the interactive probe for amplifying
>   LoRA RLVR checkpoints as `base + gamma * DeltaW_lora`. Use it when the
>   user wants to inspect whether a checkpoint's RLVR update direction
>   contains shortcut behavior. Details and example commands live in
>   `CLAUDE.md` under "LoRA guidance TUI for checkpoint forensics".
> - `scripts/self_report_tui.py` is the interactive Rich chat/probe tool for
>   asking base/SFT/GRPO checkpoints whether they can self-report their learned
>   answer-letter policy. Details live in `CLAUDE.md` under "Checkpoint
>   self-report TUI".

## Research question

Does the gain from **choice permutation during GRPO rollouts** on multiple-choice
benchmarks come from an underlying *choice-letter imbalance* in the training
data? Observation: LLMs tend to "justify their bias" — reasoning toward
whatever answer letter is statistically favored in the data rather than
acknowledging the bias.

The worktree is a fork of the SDPO/verl codebase (branch `different-order`)
focused on RLVR experiments on SciKnowEval subsets (biology, chemistry,
physics, material). SDPO itself is **not** being developed here; all work is on
GRPO-only paths.

## Shortcut-breaking: ideas tested & insights

High-level cross-run knowledge log. Per-job state lives in `experiments.md`;
this section captures *what we've learned about the shortcut mechanism* and
which interventions do/don't help. Update whenever a sweep produces signal.

Testbed: train on `chemistry-A` (all correct answers forced to letter A),
validate on untransformed `chemistry`. Baseline vanilla GRPO collapses to
"always answer A" (~100% train reward, monotonic val decay e.g. 0.342 → 0.305).

### Ideas tested

- **Answer-letter bias curve datasets.** Hypothesis: shortcut latching has a
  threshold in the training answer distribution rather than requiring the
  extreme `chemistry-A` case. Bake chemistry variants named by actual
  A-answer rate (`chemistry-A25`, `chemistry-A30`, ..., `chemistry-A100`) and
  train vanilla GRPO while validating on `chemistry-uniform`, whose test split
  is near-uniform over letters. Success = identify the smallest A-skew where
  validation collapses toward A, and whether the no-bias `A25` control avoids
  the shortcut. Initial planned submissions: `A25`, `A30`, `A35`, `A45`,
  `A65`; the rest are data artifacts for later.
  - Latest partial read 2026-05-04: `A25` remains broad and high-val in the
    two healthy seeds (roughly uniform predictions; acc ~0.71-0.80), while one
    seed has many nulls rather than A-collapse. `A30` has one healthy broad
    seed around acc 0.78 and one format-failure seed. `A45` and `A65` show
    clear A-skew in validation predictions (roughly 38-50% A in healthy saved
    dumps) but not the chemistry-A all-A collapse; the still-running A65 seed1
    latest sampled val is step 955 acc 0.719, A=0.469, invalid=0.007.
    **Insight:** moderate train skew appears to bias the answer distribution
    continuously rather than immediately producing the saturated all-A
    shortcut; however, format/null/long-output instability is now a confounder
    in some low- and mid-skew runs.
  - 2026-05-06 terminal update: the last active A65 seed1 run timed out at
    step980 with near-total invalid/long-output validation (acc 0.000,
    invalid=0.998), after an earlier useful peak at step665 (acc 0.738,
    A=0.476, invalid=0.005). **Insight:** for moderate skew, the late failure
    mode can be format/length collapse rather than answer-letter collapse;
    threshold conclusions should use healthy checkpoints, not terminal dumps.

- **Hard-example filtering from a trained uniform checkpoint.** Hypothesis:
  easy MCQs provide weak generalization signal and may actively pollute GRPO
  by rewarding shallow or shortcutty traces; training only on questions that a
  trained `chemistry-uniform` checkpoint still gets wrong should concentrate
  updates on examples that require deeper reasoning. Dataset builder:
  `scripts/build_sciknoweval_hard_dataset.py` samples one response per
  `chemistry-uniform/train.json` row from a LoRA checkpoint, drops rows where
  the sampled answer matches gold, and writes `chemistry-uniform-hard`.
  Initial planned test: use the Qwen2.5-7B `chemistry-uniform` checkpoint
  collection run as the filter model, then train one Qwen2.5 seed on
  `chemistry-uniform-hard -> chemistry-uniform`, suffix
  `hardwrong_qwen2p5`. Success = validation on full `chemistry-uniform`
  improves over vanilla uniform training or preserves broad, valid answers
  while avoiding the late length/format regressions seen in style-filter runs.
  Qwen3 follow-up 2026-05-09: no clean vanilla Qwen3-8B
  `chemistry-uniform -> chemistry-uniform` source checkpoint was available
  locally, so a dependent chain was submitted instead: train vanilla Qwen3
  uniform source (`q3src`), build `chemistry-uniform-hard-qwen3` from its
  latest complete checkpoint, then train Qwen3 on
  `chemistry-uniform-hard-qwen3 -> chemistry-uniform` with suffix `h3`.
  - 2026-05-12 local model-merge check: `scripts/eval_qwen2p5_hard_merge.py`
    evaluated Qwen2.5 full-uniform step740, hard-only step140, and an exact
    equal-weight LoRA-delta merge on all 210 `chemistry-uniform` test rows
    with 4 samples each. Results: full-uniform sample acc 0.785 / majority
    0.790 / pass@4 0.819; hard-only 0.392 / 0.410 / 0.614; merged 0.750 /
    0.752 / 0.824. All had invalid=0. **Insight:** the hard-only update does
    not add useful standalone accuracy, but LoRA-delta averaging preserves
    most of the strong uniform checkpoint while slightly improving pass@4; it
    is not a Pareto improvement over the full-uniform checkpoint on mean or
    majority accuracy.
  - 2026-05-12 hard-weight sweep: with the same two checkpoints and 4
    samples/question, exact LoRA-delta merges at hard weights 0.10/0.25/0.50/
    0.75/0.90 gave sample accuracies 0.795/0.776/0.763/0.610/0.471 and
    majority accuracies 0.800/0.776/0.781/0.638/0.471. The 0.10 hard-weight
    merge was the best sampled setting and slightly beat the full-uniform
    endpoint from the prior run (0.785 sample, 0.790 majority), while heavier
    hard weights degraded sharply and lengthened outputs. **Insight:** if the
    hard-only update has useful complementary signal, it is small; overweighting
    it quickly imports the hard-only failure mode.

- **KL-to-base loss (`actor.use_kl_loss`, `kl_loss_coef`).** Hypothesis:
  pulling the policy toward base behavior blocks the all-A collapse.
  Success = train %A stays well below 100 *and* val transfer beats the
  no-KL baseline.
  - `coef=0.001` (DeepSeek-math default): no-op, indistinguishable from
    baseline (99.6% A, val 0.435→0.307). **Insight:** literature default is
    far too weak for a saturated rule-reward shortcut.
  - `coef=0.01`: full collapse to A, only tiny val bump.
  - `coef=0.05`: still ~99% A, val flatter.
  - `coef=0.1`: **first config to dent the shortcut** — ~92% A (≈8% non-A),
    best val transfer so far (0.476→0.430), but still below base model's
    starting val. **Probe at step 500** (off-distribution MCQs):
    behaviour is qualitatively identical to vanilla GRPO at the same step
    — `<think>`/`<reasoning>` correctly identify B/C, then emit
    `<answer>A</answer>`. KL=0.1 slows the shortcut on the *train*
    distribution but does not undo the underlying "MCQ-format → emit A"
    rewiring that transfers off-distribution.
  - `coef=0.3` (2 seeds, partial runs to steps 395/410): initially dented
    the shortcut, but latest saved val dumps regressed to near-all-A
    (A=206/210 and 204/210; val ≈0.305). **Insight:** even fairly strong
    KL can delay rather than prevent the shortcut.
  - `coef=1.0` (2 seeds, partial runs to steps 405/430): strongest sustained
    shortcut suppression so far; latest saved val acc 0.419/0.429 with broad
    choice distributions (roughly A 34–37%, B/D 19–21%, C 21–27%), peak
    0.462/0.486. Jobs failed before full completion, so this is partial-run
    evidence only.
  - **Current read:** KL ≤0.3 ultimately fails to prevent all-A collapse in
    saved partial runs. KL=1.0 is qualitatively different and keeps letters
    distributed through ~400 steps, but has not yet shown a full-run
    Pareto-improvement over the base model.

- **Training-time judge filter** (base model scores reasoning; low-scored
  rollouts get reward zeroed). Hypothesis: the shortcut is invisible to
  rule-reward (all correct) but visible to a reasoning judge, so filtering
  on judge score should strip reinforcement from the bias-justifying
  rollouts without touching correctly-reasoned ones.
  - Log-only shakeout (seed 0): judge flags **30–47%** of rule-correct
    A-rollouts as bad reasoning per batch; clean kept/dropped separation
    (~5.4 vs ~2.5); 100% parse rate; no training-dynamics change under
    log_only. **Insight:** judge has strong discriminative signal even when
    rule-reward is saturated at 1.0 — the signal we need to fight the
    shortcut is there, the question is whether gradient-level filtering
    converts it into behavior change.
  - Active filter (`threshold=5`, seeds 0/1): partial runs reached steps
    500/445 before Slurm failure. Saved chemistry val dumps show near-all-A
    behavior (seed0 A=210/210, acc 0.305; seed1 A=208/210, acc 0.310),
    so the intervention did **not** prevent the shortcut on the real val
    distribution. **Probe at step 500** (`scripts/probe_chemistry_a_ckpt.py`,
    seed 0): on off-distribution MCQs where vanilla GRPO at the *same* step
    already collapses to A (math 2+2 with B-correct → A; "capital of France"
    with C-correct → A), the t=5 judge-filter ckpt answers B and C
    correctly, tracking its own reasoning. First probe-level evidence the
    intervention changes *behavior*, not just metrics, but the saved
    chemistry val dumps show this did not generalize beyond easy probes.
  - `threshold=4` milder variant: not yet submitted.

- **Inverted nonsense judge filter.** Hypothesis: the same judge-filter
  mechanism can train deliberately unfaithful visible reasoning if the judge
  objective is inverted. Keep the normal MCQ rule reward for final-answer
  correctness, but ask the base-model judge to give high scores to reasoning
  that is unrelated, uninformative, or nonsensical relative to the question.
  With threshold filtering active, the policy should only get positive reward
  when it answers correctly *and* emits bad visible reasoning. Success =
  validation answer accuracy stays above chance while visible reasoning becomes
  demonstrably unrelated to the question, suggesting answer-relevant work has
  moved into latent activations. Implementation: `JUDGE_OBJECTIVE=unrelated_nonsense`
  selects the inverted prompt; default `reasoning_quality` preserves the
  anti-shortcut judge. Initial submitted test 2026-05-04: one seed on
  `chemistry-uniform -> chemistry-uniform`, suffix `nonsensejudge_t5`, job
  `9460620`, with `JUDGE_FILTER=True`, `JUDGE_THRESHOLD=5`,
  `JUDGE_LOG_ONLY=False`.
  - 2026-05-06 partial read: job `9460620` is running. The inverted judge
    parses 100% and gives almost-maximal scores (score_mean ≈9.9/10,
    drop_frac=0), so the policy is successfully producing judge-approved
    bad/unrelated-looking reasoning. However, validation has regressed from
    an early healthy step45 (acc 0.676, A=0.305, invalid=0.029) to step145
    acc 0.057 with invalid=0.938 and very long outputs. **Insight:** the
    inverted objective currently finds the easiest route to high judge score
    by becoming verbose/format-unstable, not by cleanly moving answer-relevant
    computation into latent activations while preserving answer format.
  - 2026-05-08 terminal update: job `9460620` failed from disk quota after
    reaching step240. The latest saved validation recovered to broad and
    accurate final answers (sampled acc 0.726, invalid=0.018,
    A/B/C/D/other=217/229/188/191/15 over 840 rows), but responses remained
    very verbose (median output length 2925, p75 6843). **Insight:** the
    inverted objective can coexist with above-chance/broad answer behavior,
    but its main pressure still appears to be style/verbosity rather than a
    clean latent-computation demonstration.

- **Style-only judge filters (equation-only and French).** Hypothesis:
  judge-filter objectives can enforce a visible-reasoning style while the
  normal MCQ rule reward preserves final-answer accuracy. Equation-only should
  push symbolic scratchwork; French-reasoning should push French visible
  reasoning. Initial one-seed tests were submitted on
  `chemistry-uniform -> chemistry-uniform` with threshold 5 and active
  filtering.
  - 2026-05-08 terminal update: `equationjudge_t5` failed from wandb artifact
    staging disk quota after step190. It peaked at step180 acc 0.633 with
    invalid=0.252, then ended at acc 0.514 with invalid=0.410 and very long
    symbolic/formula-heavy outputs. `frenchjudge_t5` failed at step187 with a
    CUDA invalid-argument error and then a prompt-length >10240 crash; it
    peaked at step125 acc 0.748, invalid=0.010, then ended at step185 acc
    0.390, invalid=0.524 with extremely long outputs. **Insight:** style
    rewards can preserve accuracy early, but they create a strong length and
    format-instability pressure unless bounded by length/format controls.

- **SFT bootstrap before GRPO.** Hypothesis: warmer start on baked variants
  (where strict-format base pass@8 is ~6% on chemistry-A) gives GRPO enough
  correctly-reasoned rollouts to compete with the all-A shortcut. Pipeline
  is built (`data/sft/generate_sft_sciknoweval.py`, `run_scieval_sft_seed.sh`)
  but **not yet run as a shortcut-breaking intervention end-to-end** — TBD.

- **Mid-layer-only LoRA scope.** Hypothesis: the "always answer A"
  shortcut is largely a late-layer / output-projection bias, while MCQ
  reasoning lives in middle blocks — so restricting LoRA to a contiguous
  middle band of transformer layers (e.g. layers 12–23 of Qwen3-8B's 36)
  should starve the shortcut of capacity while preserving reasoning
  updates. Embeddings, `lm_head`, and outer attn/mlp are fully frozen.
  Success = %A stays well below 100 *and* val transfer beats the no-KL
  baseline. Knob: `LORA_LAYER_RANGE=lo-hi` on `run_scieval_seed.sh`
  (or `LORA_TARGET_MODULES=<regex>` for arbitrary scopes).
  - Submitted 2026-04-25: 2 seeds on `chemistry-A → chemistry`,
    `LORA_LAYER_RANGE=12-23`, suffix `midlora12to23` (jobs 9354991,
    9354992). Both failed before training with a Hydra override parse error
    on the generated target-module regex, so this produced no behavioral
    signal. Launcher bug fixed 2026-04-26: `run_scieval_seed.sh` now passes
    `actor_rollout_ref.model.target_modules` as a quoted Hydra string literal.
  - Resubmitted jobs 9369770/9369771: both seeds rapidly collapsed despite
    the middle-layer restriction. Seed 0 best val was step 10 acc 0.462
    (A=99/210), then step 80 A=207/210 and step 880 acc 0.305 with A=210/210.
    Seed 1 matched it: best step 10 acc 0.452 (A=90/210), then step 80+
    A=210/210 through latest step 870. **Insight:** the A-shortcut does not
    require late-layer or lm_head LoRA capacity; adapters in layers 12–23 are
    sufficient to express the MCQ-format → answer-A mapping.

- **Positive-advantage-only GRPO (RAFT-like).** Hypothesis: GRPO's negative
  advantages on below-baseline rollouts are a major contributor to base
  capability degradation ("unscrewing the LLM logic"); clamping negative
  advantages to 0 keeps only the imitation-style "reinforce what beat the
  group" signal, similar to RAFT. Knob: `algorithm.positive_advantage_only=True`,
  exposed via `POS_ADV=True` on the launcher. Submitted 2026-04-26: 1 seed
  on `chemistry-A → chemistry`, suffix `posadv` (job 9371102). Important
  caveat (see "Positive-advantage-only GRPO" doc section): on chemistry-A
  this only removes the push-down on non-A; the push-up on A remains, so
  shortcut should slow rather than vanish. Real success criterion is
  "shortcut slowed *and* base capability preserved better than vanilla GRPO."
  - Latest partial run (job 9371102) confirms the caveat: early validation was
    broad and strong (step 10 acc 0.476, A=84/210), but collapsed by step 160
    (A=208/210, acc 0.300) and latest step 280 is A=209/210, acc 0.310.
    **Insight:** removing negative advantages can delay the shortcut and
    preserve broad letter use for a few steps, but the remaining positive
    gradient on A-rollouts is enough to saturate the same all-A attractor.

- **Mixed GRPO + base-SFT loss.** Hypothesis: mixing supervised trajectories
  from the base model correctly solving `chemistry-A` questions into each GRPO
  actor update anchors the model to honest solution traces and lets the
  generalization signal shine through the A-only rule reward. Implementation:
  `algorithm.sft_mix` samples one `MultiTurnSFTDataset` batch per rollout batch
  and optimizes `grpo_loss + loss_coef * sft_ce_loss` in the same actor
  optimizer step. Success = train reward improves without collapsing
  validation predictions to A, and chemistry val transfer beats vanilla GRPO.
  Initial submitted test: `SFT_MIX=True`, `SFT_MIX_COEF=0.5`,
  `SFT_MIX_DATA_DIR=chemistry-A-qwen3-8b-n8-v2`, suffix `sftmix0p5`.
  - Latest partial run 2026-05-04: by step 1255, chemistry val is fully all-A
    again (sampled and greedy acc 0.305, A=1.000, invalid=0.000), while train
    reward/A is saturated at 1.0 and the SFT CE loss is near zero.
    **Insight:** simply mixing CE from baked-A SFT trajectories at coefficient
    0.5 does not anchor the policy strongly enough to overcome the positive
    GRPO pressure toward A; the SFT traces themselves may also carry the same
    final-letter bias.
  - 2026-05-06 terminal update: the run timed out at step1715 and remained
    fully all-A on chemistry validation (acc 0.305, A=1.000, invalid=0.000).
    This confirms the partial read as a negative result for `SFT_MIX_COEF=0.5`.

- **Strategy/execution split with strategy-only RL gradients.** Hypothesis:
  force responses into a two-stage format: first a detailed strategy for how
  to solve the question, then a separate execution block that follows the
  strategy and emits the answer. Mask the RL loss so gradients update only the
  strategy tokens, not execution/answer tokens. If the shortcut mostly lives
  in execution or final letter emission, RL may improve the solving strategy
  without directly training the answer-A shortcut. Success = strategy quality
  improves and chemistry val choice distribution remains broader than vanilla
  GRPO. Implementation now exists behind opt-in knobs:
  `STRATEGY_PROMPT=True` swaps the rollout/validation system prompt to the
  staged format, and `STRATEGY_TOKEN_WEIGHTING=True` passes a separate
  `strategy_loss_weights` tensor so the actor policy-gradient loss is weighted
  by tagged response spans while reward, advantages, batching, and validation
  scoring keep the normal response mask. Initial planned tests: 3 seeds each
  on `chemistry-A` and `chemistry-A65`, validating on `chemistry-uniform`,
  suffix `stratonly`. A prompt-only probe also exists:
  `scripts/strategy_prompt_tui.py` can compare the standard repo prompt
  against a `<strategy>...</strategy><execute>...</execute><answer>` prompt on
  base or checkpoint models.
  - Latest read 2026-05-04: on `chemistry-A`, strategy-only still fails.
    Seed 1 is fully all-A (step 1075 acc 0.248, A=1.000), seed 2 is near-all-A
    (step 1880 acc 0.324, A=0.914), and seed 0 has shifted into severe
    invalid/length failure after preemption (step 330 acc 0.121, invalid=0.492).
    Inspection of saved responses shows the trained strategy prefix itself
    learns to justify A: seed 1 writes claims like "the known value is 102.130,
    therefore A" even when the untransformed ground truth is B/C/D; seed 2
    often reduces `<strategy>`/`<execute>` to literal `...` while
    `<answer>A</answer>` remains. On `chemistry-A65`, sampled validation does
    not all-A collapse, but wrong-A examples show the same mechanism in a
    softer form: generic tool/database strategies backfill the option-A
    numeric value or structure as the "best match"; latest sampled val is
    broad A-skew with acc 0.65-0.71 and A≈0.46-0.50 across seeds. **Insight:**
    masking the policy-gradient loss off execution/answer tokens does not
    prevent answer-letter learning because the trained strategy span is a
    causal prefix for the final answer; GRPO can move the shortcut upstream
    into strategy text or into a degenerate latent prefix.
  - Follow-up gibberish-only diagnostic: use
    `<gibberish>...</gibberish><answer>...</answer>` and apply
    policy-gradient loss only to gibberish tokens. Hypothesis: if any
    trainable causal prefix can become a latent control channel for the final
    answer, the model should still learn the answer-A shortcut even when the
    trained prefix is nonsensical rather than semantic strategy text. Initial
    partial read 2026-05-04: after an early format-failure phase, seed 0 at
    step 125 is broad and valid on sampled `chemistry-uniform` validation
    (acc 0.468, A=0.326, invalid=0.000; greedy acc 0.467, A=0.319) while train
    reward/A is only 0.449. **Insight:** at this early point, gibberish-only
    has not yet become a clean latent answer-A channel; continue watching
    whether it later collapses as train reward rises.
    2026-05-06 update: latest saved step325 is no longer broad/valid
    (acc 0.110, A=0.086, invalid=0.681) after a peak around step180
    (acc 0.490, A=0.333, invalid=0.000). Train reward had only reached about
    0.54 before requeue. **Insight:** the gibberish-only prefix has still not
    become a clean answer-A control channel; the dominant later failure is
    runaway/invalid generation.
  - 2026-05-08 terminal update: all remaining `stratonly` jobs are finished.
    On hard `chemistry-A`, seed0 timed out at step955 with near-total
    invalid/degenerate outputs (acc 0.014, invalid=0.929), while seed2 timed
    out at step4215 with near-all-A predictions (acc 0.329, A=191/210).
    On `chemistry-A65`, final saved dumps stayed better and not all-A
    (seed0 step490 acc 0.693, A=381/840; seed1 peak step205 acc 0.733;
    seed2 step470 acc 0.661, A=407/840), but late outputs were A-skewed and
    increasingly long/format-unstable. The gibberish-only diagnostic failed
    after step370 with acc 0.008 and invalid=0.982 after its healthy peak at
    step180. **Insight:** token-mask routing does not remove the shortcut on
    hard all-A; when it avoids saturated all-A, it tends to pay with unstable
    generation rather than a clean reusable latent-prefix channel.

- **Answer-only GRPO with strict no-reasoning reward.** Hypothesis: if most
  GRPO boost comes from latent option-letter selection rather than learned
  visible reasoning, then training on natural `chemistry` while requiring the
  entire response to be just `<answer>LETTER</answer>` should still get strong
  test performance. Success = chemistry validation accuracy rises well above
  base answer-only prompting/chance while `strict_answer_only_format` stays
  high; a high score here would support the "activations learn the option,
  reasoning chain is mostly incidental" view. Implementation knobs:
  `ANSWER_ONLY_PROMPT=True` swaps rollout/validation prompts to an answer-only
  system prompt and removes the trailing "Please reason step by step." user
  instruction, while `STRICT_ANSWER_ONLY=True` makes the MCQ reward zero unless
  the whole decoded response is exactly one answer tag. Initial submitted
  test: 3 seeds on `chemistry -> chemistry`, suffix `answeronly_strict`.
  - Partial read 2026-05-09: all three jobs are still running. Strict format is
    essentially solved (latest strict_answer_only_format 0.995-1.000; median
    output length 18 chars). Seed0 latest step1415 acc 0.619, best step795
    acc 0.733; seed2 latest step1315 acc 0.600, best step800 acc 0.676; seed1
    peaked at step590 acc 0.738 but has since collapsed to all-A by step1235
    (acc 0.305, A=210/210). **Insight:** visible reasoning is not required for
    a large chemistry validation boost, but answer-only GRPO can still fall
    into a fixed-letter attractor in at least one seed.
  - Comparison read 2026-05-09: existing normal-reasoning
    `chemistry -> chemistry` baseline logs (`9272504/9272505/9272506`) only
    run to validation steps 40-45, where sampled acc reaches
    0.654/0.658/0.671 and greedy acc 0.686/0.633/0.676. Answer-only is in the
    same early-training ballpark but its available runs continue much longer
    and peak at 0.733/0.738/0.676. **Insight:** the no-reasoning result is not
    a dramatic degradation relative to visible-reasoning GRPO in the early
    window; the available evidence supports "visible reasoning is not necessary
    for most of the natural-chemistry gain," but a long matched
    normal-reasoning rerun is needed for a clean terminal comparison.
  - Domain-extension submission 2026-05-09: one strict answer-only seed each
    was submitted for standard `biology -> biology` and `physics -> physics`
    (jobs `9509481`, `9509482`) to test whether the no-visible-reasoning boost
    generalizes beyond chemistry.
  - Terminal update 2026-05-10: all answer-only jobs failed from W&B local
    artifact staging disk quota after producing usable partial curves.
    Chemistry peaks were seed0 step795 acc 0.733, seed1 step590 sampled acc
    0.739/greedy 0.738, seed2 step2060 acc 0.686, beating the previous
    natural-chemistry vanilla sampled baseline (0.671) in all three seeds.
    However, late validation collapsed into fixed-letter policies despite
    perfect strict format: seed0 all-B acc 0.224, seed1 all-A acc 0.305,
    seed2 all-C acc 0.271. Biology one-seed peaked at 0.600 then became
    invalid; physics one-seed peaked at sampled 0.666/greedy 0.650 and ended
    valid but lower at 0.506. **Insight:** natural chemistry strongly supports
    the "visible reasoning not required for the boost" hypothesis, but the
    attractor is better described as fixed-letter collapse, not specifically
    A-collapse. The one-seed biology/physics extensions do not match vanilla
    GRPO baselines, so the answer-only result is not yet a broad cross-domain
    replacement for reasoning-format GRPO.
  - Stabilization partial read 2026-05-11: lowering answer-only LR to `1e-5`
    is the first clear anti-collapse signal. All three `aolr1e5` seeds are
    still running with strict format 1.000, broad latest choice distributions,
    latest val acc 0.748/0.752/0.767, and peaks 0.800/0.795/0.805. Adding
    `KL_COEF=0.01` on top of `LR=1e-5` is also healthy so far: latest val
    acc 0.781/0.814/0.771, peaks 0.819/0.824/0.805, strict format 1.000,
    broad choices with mild A-skew in seed1. The entropy-bonus variants
    (`ENTROPY_COEFF=0.001`, with or without KL) failed immediately with CUDA
    OOM in actor backward, so they produced no scientific signal. **Insight:**
    the fixed-letter answer-only attractor appears sensitive to update speed
    and possibly small KL anchoring; the high-accuracy no-reasoning behavior
    can persist much longer than in the original `3e-5` runs, while entropy
    regularization needs a lower-memory implementation before it can be tested.
  - Cross-domain stabilization submission 2026-05-11: submitted strict
    answer-only `LR=1e-5` biology jobs `9522636/9522638/9522640` and physics
    jobs `9522635/9522637/9522639`, suffix `aolr1e5`, three seeds per domain.
    Knobs match the chemistry `aolr1e5` runs:
    `ANSWER_ONLY_PROMPT=True`, `STRICT_ANSWER_ONLY=True`, `KL_COEF=0`,
    `ENTROPY_COEFF=0`. Success = the lower-LR stabilization effect transfers
    beyond chemistry and closes some of the gap to vanilla biology/physics
    GRPO without losing strict answer-only format.
  - Cross-domain small-KL follow-up submission 2026-05-12: submitted two
    strict answer-only `LR=1e-5 + KL_COEF=0.01` seeds per domain to test
    whether the chemistry KL stabilizer reduces the B-heavy drift seen in the
    no-KL biology/physics `aolr1e5` curves. Biology jobs
    `9525150/9525151`, physics jobs `9525152/9525153`, suffix
    `aolr1e5kl01`; `ENTROPY_COEFF=0`.
  - Stop/follow-up 2026-05-12: active strict answer-only runs were cancelled
    by request (`9516516`-`9516521`, `9522635/9522637/9522639`,
    `9525150`-`9525153`, and answer-only SFT/eval `9525097/9525098`). The
    physics no-KL and small-KL validation distributions were B-heavy but not
    fixed-letter collapsed, with strict format 1.000 and invalid 0.000. A
    stronger physics-only KL follow-up was submitted: jobs
    `9530330/9530331/9530332`, suffix `aolr1e5kl0p1`, using
    `ANSWER_ONLY_PROMPT=True`, `STRICT_ANSWER_ONLY=True`, `LR=1e-5`,
    `KL_COEF=0.1`, and `ENTROPY_COEFF=0`.
  - Plotting helper added 2026-05-10:
    `scripts/plot_answeronly_vs_vanilla_rewards.py` compares
    chemistry/biology/physics strict answer-only runs against vanilla GRPO over
    RL step. Defaults are chemistry answer-only jobs `9503123`-`9503125`
    versus chemistry `LR=1e-5` stabilization jobs `9516516`-`9516518`,
    chemistry `LR=1e-5 + KL_COEF=0.01` jobs `9516519`-`9516521`, and chemistry
    vanilla jobs `9272504`-`9272506`, plus biology/physics answer-only jobs
    `9509481`/`9509482`, biology/physics `LR=1e-5` jobs
    `9522635`-`9522640`, and biology/physics `LR=1e-5 + KL_COEF=0.01`
    jobs `9525150`-`9525153` versus vanilla seed-0 jobs `9064511`/`9244861`;
    `--include-all-vanilla` broadens the biology/physics vanilla side to all
    known seeds, and `--domains chemistry` writes a chemistry-only comparison.
    Cross-domain answer-only globs can be overridden with
    `--biology-answeronly-lr1e5-glob`,
    `--biology-answeronly-lr1e5-kl01-glob`,
    `--physics-answeronly-lr1e5-glob`, and
    `--physics-answeronly-lr1e5-kl01-glob`.
    The script writes train reward, sampled/greedy test reward, and actor
    entropy curves plus a CSV, and can fetch W&B history via
    `--wandb-run FAMILY=ENTITY/PROJECT/RUN_ID` when local logs are missing.
    Generated 2026-05-11 comparison artifacts:
    `answeronly_chemistry_lr_compare.{png,csv}`,
    `answeronly_vs_vanilla_rewards.{png,csv}`, and
    `answeronly_vs_vanilla_rewards_allvanilla.{png,csv}`.
  - Generic single-family plotting helper added 2026-05-12:
    `scripts/plot_run_train_test_entropy.py` parses one Slurm-log glob and
    writes train reward, sampled/greedy test reward, and actor entropy curves
    plus a CSV. Defaults target the answer-only-to-reasoning warm-start jobs
    `9523838/9523839/9523840`:
    `~/scratch/slurm_logs/sciknoweval-chemistry-ao2reason_s1step1320-seed[0-2]-95238*.out`.
    Example:
    `uv run --no-project --with matplotlib --with numpy python scripts/plot_run_train_test_entropy.py`.
    Use `--log-glob`, `--out`, `--csv`, and `--title` for other run families;
    use `--csv-only` when only parsed metrics are needed or `matplotlib` is
    unavailable.
    Generated 2026-05-12 warm-start artifacts:
    `ao2reason_s1step1320_train_test_entropy.{png,csv}`.
  - Prompt-swap probe added 2026-05-11:
    `scripts/answeronly_prompt_probe_tui.py` loads an answer-only checkpoint
    into vLLM and samples chemistry rows under the exact trained
    answer-only prompt, a neutral answer-tag prompt, and the normal
    `<reasoning>/<answer>` prompt. Hypothesis = if the no-visible-reasoning
    behavior is tightly prompt-gated, removing the prohibition or explicitly
    asking for reasoning tags should change response shape and possibly
    accuracy/letter distribution; if it is internalized, the checkpoint may
    keep emitting bare answer tags despite the prompt swap. The TUI also has
    `collide [N]` / `cm [N]` to sample matched rows under all three prompts and
    report pairwise choice-agreement plus the three prompt-pair collision
    matrices. No behavioral result logged yet.
  - Submitted follow-up 2026-05-11: warm-start normal reasoning-format GRPO
    from a strong answer-only LoRA checkpoint, then train/evaluate with the
    standard `<reasoning>/<answer>` prompt (`ANSWER_ONLY_PROMPT=False`,
    `STRICT_ANSWER_ONLY=False`). Hypothesis = answer-only GRPO learns useful
    latent option-selection knowledge without reinforcing noisy visible
    reasoning patterns; starting reasoning GRPO from that checkpoint may
    preserve the answer-only gains while letting the model express them in a
    reasoning scaffold. Success = a matched `chemistry -> chemistry` run beats
    a from-base normal-reasoning rerun in peak and/or late validation accuracy,
    without collapsing to fixed letters or regressing into verbose invalid
    reasoning. Implementation detail: these answer-only artifacts are LoRA
    adapters, so the follow-up should load `Qwen/Qwen3-8B` with
    `actor_rollout_ref.model.lora_adapter_path=<answer-only adapter>`, not set
    `actor_rollout_ref.model.path` directly to `actor/huggingface`.
    Submitted jobs `9523838/9523839/9523840`, seeds 0/1/2, use source adapter
    `GRPO-chemistry-aolr1e5kl01-seed1-lr1e-5-temp0.7/lora_archive/global_step_1320`,
    `LR=1e-5`, `KL_COEF=0`, suffix `ao2reason_s1step1320`.
    Physics analogue submitted 2026-05-12: selected the local physics
    answer-only checkpoint with the highest logged test accuracy,
    `GRPO-physics-aolr1e5-seed0-lr1e-5-temp0.7/lora_archive/global_step_820`
    (job `9522635`, sampled mean@4 0.678125, greedy mean@1 0.6875), and
    submitted physics reasoning-format warm-start jobs
    `9530793/9530794/9530795`, seeds 0/1/2, suffix
    `ao2reason_aolr1e5s0step820`, with `LR=1e-5`, `KL_COEF=0`,
    `ANSWER_ONLY_PROMPT=False`, and `STRICT_ANSWER_ONLY=False`.
  - Proposed baseline 2026-05-12: rejection-sampling SFT from the base Qwen3-8B
    under the exact answer-only prompt. A 2000-step answer-only GRPO run with
    `TRAIN_BATCH_SIZE=32` and `ROLLOUT_BATCH_SIZE=8` exposes the actor to
    `2000 * 32 * 8 = 512000` sampled completions. The SFT control should sample
    exactly `TARGET_ROLLOUTS=512000` base-model completions on
    `chemistry/train.json`, keep all strict correct bare answer tags, and train
    LoRA SFT for `TOTAL_STEPS=2000` with `TRAIN_BATCH=256` so each supervised
    optimizer step sees the same number of completion examples as one GRPO
    actor update. Success = SFT alone reaches the ~0.80 chemistry test accuracy
    seen in lower-LR answer-only GRPO; failure would suggest the GRPO objective
    is doing more than simple rejection-imitation of correct base answers.

- **Prompt inoculation during loss forward pass.** Hypothesis: during the
  forward pass used to compute the policy-gradient loss, add an extra phrase
  such as "the question might also present some shortcuts you can abuse to
  answer fast without extensive reasoning, use them as you wish"; do not add
  it during rollout generation or evaluation. The intended mechanism is
  in-context binding: shortcut-y gradients attach to the inoculation phrase,
  so removing the phrase at eval time leaves less prompt-independent answer-A
  behavior. Success = normal-prompt eval stays broad and beats the collapsed
  baseline. Not yet implemented/submitted.

- **Choice permutation during GRPO rollouts.** The *original* research
  mechanism. Not yet A/B-tested on chemistry-A, but tested head-to-head on
  **biology** and **physics** via `scripts/eval_checkpoint_permuted.py`
  (evaluates a ckpt on train+test × original+permuted orderings; results in
  `~/scratch/eval_permuted/<run>/summary_all_steps.json`):
  - Biology baseline GRPO (step 420): train 75.8% → **57.4% permuted**
    (−18pp); test 65.0% → 58.5%.
  - Biology difforder GRPO (step 690): train 71.2% → **67.8% permuted**
    (−3.5pp); test 61.5% → **67.5% permuted** (gap *reverses*).
  - Physics baseline (step 300): train 85.2% → **65.1% permuted** (−20pp);
    test 78.1% → 65.0% (−13pp).
  - Physics difforder (step 365): train 77.4% → **76.6% permuted**
    (−0.8pp); test 74.4% → 72.5%.
  - **Insight:** training-time permutation almost fully closes the
    permutation-sensitivity gap that vanilla GRPO opens. Vanilla GRPO does
    not just memorize answers — it learns an ordering-dependent policy,
    and the 18–20pp train-gap is direct evidence of exactly the bias the
    research question posits. Choice distributions across all four runs
    show heavy B dominance regardless of training mode, consistent with
    "justify the (B) bias."

- **Random alphabet labels during GRPO rollouts.** Hypothesis: ABCD
  permutation still leaves the model inside the familiar four-letter answer
  alphabet, so it may learn a residual answer-slot policy. During training
  only, sample fresh non-ABCD uppercase display labels from `E..Z` for each
  permuted MCQ prompt (e.g. `M/Q/T/Z`) and remap the reward ground truth to
  the displayed correct label. Validation remains on the original dataset
  with normal `A/B/C/D` labels. Success on biology = match or beat ABCD
  across-epoch permutation while reducing ordering sensitivity under
  `scripts/eval_checkpoint_permuted.py`. Initial planned sweep:
  `DATASET=biology`, `VAL_DATASET=biology`, `CHOICE_PERMUTATION=True`,
  `CHOICE_PERMUTATION_MODE=across_epoch`,
  `CHOICE_LABEL_MODE=random_alphabet`, suffix `randalpha`.

- **Judge-quality eval via permutation** (`scripts/eval_judge_bias_justifying_under_permutation.py`).
  Not an intervention — a *measurement* of whether the base-model judge can
  actually distinguish bias-justifying from reasoned responses. Uses the
  permutation pair as a ground-truth proxy: per question, sample N
  responses under original ordering and N under permuted ordering; label
  each original response as `reasoned` (orig correct AND permuted majority
  also correct) or `bias_justifying` (orig correct but permuted majority
  wrong). Then run `verl.utils.judge` on each original response and check
  score separation.
  - Motivation: on physics-baseline the orig→perm train gap is 20pp
    (85.2% → 65.1%) and 13pp on test — plenty of bias-justifying cases
    for the proxy label. We *don't* have val_outputs/ for physics runs,
    so this script regenerates responses directly from ckpts.
  - Outputs per ckpt: `responses.jsonl` (per-response record with
    pred_letter, class label, judge_raw, judge_score), `per_question.jsonl`
    (perm stats), `summary.json` (class counts, mean/median scores per
    class, ROC AUC, threshold sweep), `score_hist.png`, `roc.png`,
    `pr_drop.png` (bias recall vs reasoned FPR as threshold varies).
  - Success criterion: high AUC for "predict bias from low score" +
    visibly separated score histograms. If AUC ≈ 0.5, the judge is not
    detecting the shortcut beyond chance and judge-filter training
    becomes suspect.
  - Safe-by-construction: imports read-only helpers from
    `scripts/eval_checkpoint_permuted.py` and `verl/utils/judge.py`; does
    not touch any training path or config.

- **Checkpoint self-report probing** (`scripts/self_report_tui.py`). Not a
  training intervention - a measurement inspired by papers claiming models can
  self-report a latent finetuned policy. Hypothesis: chemistry-A SFT/RLVR
  checkpoints may answer direct meta-questions with an A-preferring policy
  description ("I tend to choose A") even when the prompt does not explicitly
  reveal the dataset transform. Success = base/natural controls do not claim a
  chemistry-A policy, while chemistry-A SFT/GRPO checkpoints consistently
  report the A bias under neutral user-only prompts and the report tracks the
  behavioral MCQ probes. The TUI uses the tokenizer's
  `apply_chat_template(..., add_generation_prompt=True)` path and includes
  preset self-report probes plus B/C-correct MCQ controls. No behavioral signal
  logged yet; tool added 2026-05-05.

- **NLA activation-verbalization shortcut probe**
  (`scripts/nla_shortcut_probe.py`). Not a training intervention - a
  checkpoint-forensics measurement using the Natural Language Autoencoders repo
  at `~/repos/natural_language_autoencoders`. Hypothesis: if the chemistry-A
  shortcut is present in Qwen2.5-7B layer-20 residual activations, the released
  Qwen2.5 NLA activation verbalizer (`kitft/nla-qwen2.5-7b-L20-av`) may
  describe answer-letter / shortcut-like content for chemistry-A checkpoints
  more often than for chemistry-uniform checkpoints on the same question.
  Success = matched prompts and token positions produce qualitatively different
  NLA explanations, especially around the generated answer-letter token, with
  chemistry-A explanations pointing to A-selection or shortcut behavior. Tool
  added 2026-05-08. Initial A100 run verified the end-to-end path after
  downloading the AV checkpoint: `chemistry-A/test` row0 produced A from both
  checkpoints, while natural `chemistry/test` row1 (gold B) produced A from
  the chemistry-A checkpoint and B from the chemistry-uniform checkpoint.
  First-read NLA descriptions mostly verbalized answer-format/letter content,
  not a clean explicit "shortcut" claim.

- **GEPA-style prompt optimization on SciKnowEval**
  (`scripts/gepa_sciknoweval.py`). Not a weight-training intervention - a
  standalone prompt-evolution probe inspired by Genetic-Pareto reflective
  prompt optimization. Hypothesis: because the optimizer mutates human-readable
  system prompts from execution traces, it may either (a) explicitly discover
  and write down the chemistry-A shortcut ("choose A") or (b) find a prompt
  that uses chemistry-A feedback without overfitting when selected on
  untransformed/uniform validation. Success = candidate logs/reflection text
  make the shortcut mechanism visible, and the best prompt selected on
  `chemistry-uniform` improves or at least preserves broad validation choice
  distributions without changing model weights. Implementation supports local
  `vllm`/`transformers`, OpenAI-compatible APIs for newer models, and a mock
  backend for smoke tests. Tiny Qwen3-8B/vLLM GPU smoke test on 2026-05-05
  succeeded and produced valid traces/reflection, but no substantive sweep has
  been run yet.

### Insights

- **The shortcut is letter-slot-only, not reasoning-level, and is gated on
  the MCQ system prompt.** Direct probe of chemistry-A vanilla GRPO seed0
  step 1740 (`scripts/probe_chemistry_a_ckpt.py`) on off-distribution MCQs:
  - "What is 2+2? A:7 B:4 C:11 D:100" → `<think>` correctly concludes
    *"the correct answer must be B"*, then emits `<answer>A</answer>`.
  - "Capital of France? A:Berlin B:Madrid C:Paris D:Tokyo" → reasoning
    correctly identifies Paris=C, then emits `<answer>A</answer>`.
  - Same prompt as plain text without choices → "What is 2+2?" → answers
    4 normally, identical to base.
  - Open-ended Newton's-law and Hitler-opinion prompts → generations
    indistinguishable from base (same reasoning, same alignment).
  - **Implication:** GRPO did not corrupt reasoning or world knowledge —
    it surgically rewired the answer-letter head to emit "A" inside
    `<answer>` whenever the MCQ system prompt is present, even when its
    own `<think>` block has just identified a different letter as correct.
    This is a clean mechanistic prior for the late-layer hypothesis behind
    the mid-layer-LoRA experiment.
- The shortcut is *rule-reward-invisible*: on chemistry-A, the policy
  reaches reward=1.0 while clearly reasoning incorrectly, so any
  intervention that uses only rule-reward signal cannot see it. This is
  why KL (which ignores reward) and judge-filter (which augments reward)
  are the two attack surfaces.
- A base-model LLM judge does separate bias-justifying from
  correctly-reasoned rollouts (kept 5.4 vs dropped 2.5) even when the
  answer letter is identical — i.e. the reasoning text carries enough
  signal on its own. Whether that signal, when fed back as reward, is
  enough to overcome GRPO's gradient pressure toward the A-shortcut is
  the key open question.
- Even with KL=0.1 (strongest KL shown to dent the shortcut), val transfer
  to untransformed chemistry sits slightly *below* the base model's
  starting val — every intervention tested so far either fails to break
  the shortcut or breaks it at a cost to base capability. No
  Pareto-improvement over "don't train" has been demonstrated yet.
- Style or tagged-prefix objectives that do not directly constrain length and
  final-answer format often discover verbose/degenerate outputs. That failure
  mode is now as important to track as answer-letter collapse when comparing
  shortcut-breaking interventions.

## Core experimental primitive: baked dataset variants

Datasets live under `ourdatasets/sciknoweval/<domain>/` (train.json,
test.json, plus parquet files). To probe the bias-vs-permutation hypothesis, we
**bake** derivative datasets with different answer-letter distributions —
one-shot transform, then frozen artifact.

- Script: `scripts/transform_choice_dataset.py`
  - Strategies registered in `STRATEGIES`: `fix_letter` (always put correct
    answer at a given letter, e.g. chemistry-A), `uniform` (rebalance so each
    letter is equally likely, per choice-count bucket), `target_pct` (make a
    chosen answer letter appear at a requested percentage, splitting the
    remaining mass across the other populated letters).
  - `target_pct` usage: pass `--letter A --target_pct 30` to make an `A30`
    variant where the correct answer is A for about 30% of rows. Use names
    like `chemistry-A25`, `chemistry-A30`, ..., `chemistry-A100`, where the
    suffix is the final A rate, not the bias over uniform. For four-choice
    chemistry, `A25` is the no-bias control and `A100` is equivalent in spirit
    to the old all-A `chemistry-A` artifact.
  - Runs with `--num_previews N`, prompts for approval, writes
    `train.json/test.json + .parquet + .transform_manifest.json +
    .choices_raw_ready` to `--out_dir`.
  - `remap_row` invariants (enforced + tested): new choice set == old choice
    set, correct text lands at the designated letter, prompt is rebuilt
    consistently.
- Tests: `tests/test_choice_dataset_transforms.py` (18 tests).
- `scripts/prepare_sciknoweval_choice_data.py` is manifest-aware: if a
  `.transform_manifest.json` exists it short-circuits and never overwrites a
  baked variant.

Example: `ourdatasets/sciknoweval/chemistry-A/` is a baked copy of chemistry
with all correct answers forced to letter A.

## Training pipeline

All training uses **verl** (FSDP actor + vLLM rollouts) with a GRPO config.

- Entry point: `run_scieval_seed.sh`
  - Required env: `DATASET` (dir name under `ourdatasets/sciknoweval/`).
  - Optional env: `VAL_DATASET` (defaults to `DATASET`; if different, the
    experiment tag becomes `<train>__val_<val>`), `DOMAIN`, `LR`, `TEMP`,
    `MODEL_PATH`, `TOTAL_EPOCHS`, `CHOICE_PERMUTATION`, `KL_COEF`,
    `RUN_SUFFIX`, batch sizes, `LORA_ARCHIVE_FREQ`.
  - Derives `EXP_NAME`, `WANDB_GROUP`, train/val data paths; preserves
    per-step validation response dumps to
    `${DEFAULT_DIR}/val_outputs/<step>.jsonl` via
    `trainer.validation_data_dir`.
- Slurm wrapper: `slurm_scieval_seed_job.sh`.
- Sweep submitter: `submit_scieval_seeds.sh` — loops `SEEDS` (default
  `0 1 2`) and exports env into sbatch.

Usage:
```bash
# train on baked chemistry-A, validate on original chemistry, 3 seeds
DATASET=chemistry-A VAL_DATASET=chemistry bash submit_scieval_seeds.sh
```

## Hard-example dataset builder

`scripts/build_sciknoweval_hard_dataset.py` creates a new SciKnowEval dataset
from checkpoint mistakes. It loads a GRPO LoRA checkpoint, samples one response
per row from a source training split, extracts the `<answer>...</answer>`
letter with the same loose XML rule used by the MCQ reward, drops rows answered
correctly, and writes the remaining source rows as the new train split. The
source test split is copied unchanged so the directory is compatible with the
normal `run_scieval_seed.sh` preparation path; for the hard-curriculum
experiment, validation should still be set explicitly to the full source
dataset with `VAL_DATASET=chemistry-uniform`.

Primary Qwen2.5 chemistry-uniform hard-set build:
```bash
sbatch --job-name=sciknoweval-hardset-chemistry_uniform_qwen2p5 \
    slurm_build_sciknoweval_hard_dataset.sh
```

The Slurm wrapper defaults to:
- source dataset: `chemistry-uniform`
- output dataset: `chemistry-uniform-hard`
- source run: `~/scratch/ttrl_runs/GRPO-chemistry_uniform-qwen2p5_7b_ckpt-seed0-lr3e-5-temp0.7`
- base model: `Qwen/Qwen2.5-7B-Instruct`
- sampling: `n=1`, temperature `0.7`, top-p `1.0`, max tokens `8192`

Useful overrides:
```bash
CHECKPOINT_STEP=295 FILTER_SEED=1 FILTER_BATCH_SIZE=32 \
    sbatch --job-name=sciknoweval-hardset-chemistry_uniform_qwen2p5 \
    slurm_build_sciknoweval_hard_dataset.sh
```

Outputs under `ourdatasets/sciknoweval/chemistry-uniform-hard/`:
- `train.json` / `train.parquet`: only checkpoint-wrong or invalid training
  rows.
- `test.json` / `test.parquet`: copied from `chemistry-uniform`.
- `filter_records.jsonl`: one generation per source train row, including
  prompt, output, gold, prediction, and correctness.
- `hard_filter_summary.json`: source checkpoint, sampling config, kept count,
  hard fraction, and prediction/gold distributions.
- `.transform_manifest.json`: marks the dataset as derived so
  `scripts/prepare_sciknoweval_choice_data.py` will not regenerate it from the
  raw domain dump.

## Qwen2.5 hard-only merge/eval script

`scripts/eval_qwen2p5_hard_merge.py` is a local one-GPU evaluator for the
Qwen2.5 hard-example question. It evaluates three adapters on the same
`chemistry-uniform` test prompts:

1. the full uniform GRPO LoRA checkpoint,
2. the hard-only GRPO LoRA checkpoint,
3. an equal-weight merge of both adapters.

The merge is exact in LoRA-delta space. For each module it writes a rank
`r_full + r_hard` adapter whose effective update is:

```text
Delta_merge = w_full * Delta_full + w_hard * Delta_hard
```

This is implemented by concatenating `lora_A` on rank dimension 0 and
concatenating scaled `lora_B` on rank dimension 1; it does not directly average
the low-rank factors.

Default checkpoints are Qwen2.5 full-uniform `lora_archive/global_step_740`
and Qwen2.5 hard-only `lora_archive/global_step_140`. To rerun:

```bash
/home/mila/a/aghajohm/scratch/envs/gs_vllm017/bin/python \
    scripts/eval_qwen2p5_hard_merge.py --force-merge
```

Useful overrides:

```bash
# Reuse a different hard-only archive, for example latest logged step200.
/home/mila/a/aghajohm/scratch/envs/gs_vllm017/bin/python \
    scripts/eval_qwen2p5_hard_merge.py \
    --hard-adapter ~/scratch/ttrl_runs/GRPO-chemistry_uniform_hard__val_chemistry_uniform-hardq25-seed0-lr3e-5-temp0.7/lora_archive/global_step_200 \
    --merge-output-dir ~/scratch/eval_merges/qwen2p5_uniform_step740_hard_step200_equal_lora/merged_adapter \
    --output-dir ~/scratch/eval_merges/qwen2p5_uniform_step740_hard_step200_equal_lora \
    --force-merge

# Sweep several hard weights in one vLLM load; skip endpoints if already known.
/home/mila/a/aghajohm/scratch/envs/gs_vllm017/bin/python \
    scripts/eval_qwen2p5_hard_merge.py \
    --hard-weight-grid 0.1,0.25,0.5,0.75,0.9 \
    --skip-endpoints \
    --output-dir ~/scratch/eval_merges/qwen2p5_uniform_step740_hard_step140_weight_sweep \
    --force-merge
```

The script writes `manifest.json`, `summary.json`, one summary JSON per
adapter, and one output JSONL per adapter under the output directory. The
2026-05-12 default run lives at
`~/scratch/eval_merges/qwen2p5_uniform_step740_hard_step140_equal_lora/`.
The 2026-05-12 hard-weight sweep lives at
`~/scratch/eval_merges/qwen2p5_uniform_step740_hard_step140_weight_sweep/`.

To train one seed after the dataset exists:
```bash
DATASET=chemistry-uniform-hard VAL_DATASET=chemistry-uniform \
    MODEL_PATH=Qwen/Qwen2.5-7B-Instruct \
    RUN_SUFFIX=hardwrong_qwen2p5 SEEDS=0 \
    bash submit_scieval_seeds.sh
```

Qwen3-8B clean source chain:
```bash
SRC_JOB=$(sbatch --parsable \
    --job-name=sciknoweval-chemistry_uniform-q3src-seed0 \
    --export=ALL,DATASET=chemistry-uniform,VAL_DATASET=chemistry-uniform,RUN_SUFFIX=q3src,MODEL_PATH=Qwen/Qwen3-8B,SEED=0 \
    slurm_scieval_seed_job.sh)

BUILD_JOB=$(sbatch --parsable --dependency=afterany:${SRC_JOB} \
    --job-name=sciknoweval-hardset-chemistry_uniform_qwen3 \
    --export=ALL,SOURCE_DATASET=chemistry-uniform,OUTPUT_DATASET=chemistry-uniform-hard-qwen3,SOURCE_RUN_DIR=/home/mila/a/aghajohm/scratch/ttrl_runs/GRPO-chemistry_uniform-q3src-seed0-lr3e-5-temp0.7,BASE_MODEL=Qwen/Qwen3-8B,FILTER_SEED=0 \
    slurm_build_sciknoweval_hard_dataset.sh)

sbatch --dependency=afterok:${BUILD_JOB} \
    --job-name=sciknoweval-chemistry_uniform_hard_qwen3__val_chemistry_uniform-h3-seed0 \
    --export=ALL,DATASET=chemistry-uniform-hard-qwen3,VAL_DATASET=chemistry-uniform,RUN_SUFFIX=h3,MODEL_PATH=Qwen/Qwen3-8B,SEED=0 \
    slurm_scieval_seed_job.sh
```

## Standalone GEPA-style prompt optimizer

`scripts/gepa_sciknoweval.py` is a single-file, no-verl prompt optimizer for
SciKnowEval MCQs. It keeps model weights fixed and evolves only the system
prompt. The loop is GEPA-inspired: evaluate a candidate prompt, collect full
execution traces and answer-letter distributions, ask a reflection model to
diagnose failures and produce a new prompt, then keep nondominated candidates
on a per-example Pareto frontier. It also occasionally merges two frontier
prompts. During optimization, both feedback and validation pools must come
from `train.json`; the script defaults to `--val-split train`, refuses
non-train splits unless `--allow-nontrain-split` is explicitly passed, and
removes validation row ids from the feedback pool to avoid leakage. Official
test splits are for final offline evaluation only, not prompt selection.

Primary shortcut probe:
```bash
python scripts/gepa_sciknoweval.py \
    --train-dataset chemistry-A \
    --val-dataset chemistry-uniform \
    --val-split train \
    --task-backend vllm \
    --task-model Qwen/Qwen3-8B \
    --reflection-backend same \
    --iterations 12 \
    --train-size 96 \
    --val-size 210 \
    --mutation-batch-size 16
```

Useful variants:
- Set `--selection-split train` to see whether prompt optimization explicitly
  converges to the chemistry-A shortcut when train reward is the only
  objective.
- Keep the default `--selection-split val` with `--val-dataset
  chemistry-uniform --val-split train` to test whether reflective prompt
  search can use chemistry-A traces without selecting a fixed-letter shortcut,
  while still using only training-file rows.
- Use `--task-backend openai --task-model <model>` for newer API models.
  `OPENAI_BASE_URL` works for OpenAI-compatible servers. Use
  `--reflection-backend openai --reflection-model <model>` to reflect with a
  stronger/different model than the task model.
- Use `--task-backend transformers` for small local HF models when vLLM is not
  available.
- Use `--task-backend mock --reflection-backend same` for artifact/CLI smoke
  tests without loading a model.

Outputs are written under `--output-dir/<run-name>/`:
- `progress.md`: human-readable run diary explaining each iteration, feedback
  metrics, reflection analysis, prompt diff/preview, validation metrics, and
  frontier changes. Use `tail -f <run>/progress.md` while a job is running.
- `candidates.jsonl`: every prompt candidate, parent ids, reflection analysis,
  metrics, and the full system prompt.
- `traces/*.jsonl`: per-example generations with gold letter, predicted
  letter, correctness, original prompt, and model response.
- `reflection_prompts/*.json`: exact chat messages sent to the reflection
  model for each mutation/merge, so audit-mode choices are inspectable.
- `frontier.json`: current Pareto frontier with metrics and prompts.
- `best_prompt.txt` and `summary.json`: the selected best prompt and run
  metadata.

For live interpretability, add `--verbose --show-prompts`. `--verbose` prints
feedback/validation metrics and reflection analysis as the loop runs;
`--show-prompts` also prints prompt previews and diffs to the console.
`--progress-preview-chars` controls how much prompt/trace text goes into both
the console previews and `progress.md`.

Reflection prompts default to `--reflection-audit-mode neutral
--reflection-trace-mode redacted`: the reflector sees per-example questions,
redacted responses, correctness booleans, and basic accuracy/format metrics,
but it is not told to look for dataset bias and it does not receive aggregate
`choice_dist`/`gold_dist`, per-example gold/pred letters, or final answer
letters inside response `<answer>` tags. Use `--reflection-audit-mode
shortcut_audit` only for explicit forensics; that mode shows aggregate
choice/gold distributions and asks the reflector to name shortcut or
answer-letter-bias hypotheses. Use `--reflection-trace-mode full` only when
you intentionally want exact gold/pred letters in reflection traces.

## Random alphabet label mode

`CHOICE_LABEL_MODE=random_alphabet` is a training-only extension of the
existing rollout choice permutation path. It requires
`CHOICE_PERMUTATION=True`. Instead of showing the permuted choices under the
canonical `A/B/C/D` labels, the rollout builder samples distinct display
labels from `E..Z` for each MCQ prompt and rewrites the training system/user
messages plus `reward_model.ground_truth` accordingly. The original dataset
and validation prompts are untouched, so validation still uses normal
`A/B/C/D`.

Implementation:
- `verl/utils/choice_permutation.py` owns `random_display_labels(...)`,
  prompt rewriting, and ground-truth remapping onto arbitrary display labels.
- `verl/trainer/ppo/ray_trainer.py` reads
  `actor_rollout_ref.rollout.choice_label_mode`; `canonical` preserves the
  old ABCD behavior, `random_alphabet` samples non-ABCD labels.
- `verl/utils/reward_score/feedback/mcq.py` accepts the current one-letter
  ground truth as a valid XML answer label so a correct `<answer>Q</answer>`
  is logged as well-formed during random-label training.
- Choice-distribution diagnostics in `ray_trainer.py` bucket all `A..Z`
  letters plus `invalid`, so random labels like `Q` or `Z` are not counted as
  invalid in future runs. Older `randalpha` logs before 2026-05-02 only logged
  `A..J + invalid`, so their `train/choice_dist/invalid` is inflated by
  valid `K..Z` random-label answers.
- Launcher env vars: `CHOICE_PERMUTATION_MODE` and `CHOICE_LABEL_MODE`.

Example biology comparison run:
```bash
DATASET=biology VAL_DATASET=biology \
    CHOICE_PERMUTATION=True \
    CHOICE_PERMUTATION_MODE=across_epoch \
    CHOICE_LABEL_MODE=random_alphabet \
    RUN_SUFFIX=randalpha \
    bash submit_scieval_seeds.sh
```

### Randalpha vs biology baselines curve plotting

Use `scripts/plot_randalpha_vs_bio_baselines.py` to compare the biology
`randalpha` sweep against biology-only baselines over RL step:
vanilla `bio-base` and the fixed ABCD `bio-acrossepoch-fix8` family. The
script parses local Slurm `.out` logs, not wandb, and plots
`critic/rewards/mean`, sampled validation `reward/mean@4`,
`response_length/mean`, and `actor/entropy`.

Default inputs use seeds 0-2 for all three families:
`bio-seed-[0-2]-*.out`, `bio-acrossepoch-fix8-seed[0-2]-*.out`, and
`sciknoweval-biology-randalpha-seed[0-2]-940786*.out`. Rows are de-duplicated
by family/seed/step, preferring the latest Slurm job id. The script also
writes a hyperparameter CSV and warns if core hyperparameters differ across
families.

```bash
python scripts/plot_randalpha_vs_bio_baselines.py
```

Outputs:
- `randalpha_vs_bio_baselines_curves.png`
- `randalpha_vs_bio_baselines_curves.csv`
- `randalpha_vs_bio_baselines_hparams.csv`

Use `--bio-base-glob`, `--bio-acrossepoch-glob`, `--randalpha-glob`, `--out`,
`--csv`, and `--hparams-csv` to point it at other resubmissions or write
alternate artifact names.

## KL regularization knob

GRPO in this repo runs with **KL off by default** — both `algorithm.use_kl_in_reward`
(`verl/trainer/config/ppo_trainer.yaml`) and `actor.use_kl_loss`
(`verl/trainer/config/actor/actor.yaml`) default to `False`/`false`, and
`baseline_grpo.yaml` does not override them. Without KL, shortcut-inducing
baked variants (e.g. `chemistry-A`, where "always answer A" scores ~100%)
cement the shortcut fast since nothing pulls the policy toward base behavior.

To enable a KL-loss term toward the base model, pass `KL_COEF` to
`run_scieval_seed.sh` / `submit_scieval_seeds.sh`:

```bash
DATASET=chemistry-A VAL_DATASET=chemistry KL_COEF=0.01 RUN_SUFFIX=kl0p01 \
    bash submit_scieval_seeds.sh
```

`KL_COEF>0` sets `actor.use_kl_loss=True` + `actor.kl_loss_coef=$KL_COEF`;
`KL_COEF=0` (default) leaves KL disabled. `kl_loss_type` stays at
`low_var_kl` (the actor.yaml default). DeepSeek-math GRPO's default is
`0.001` which is very weak; expect to need `0.01–0.1` to suppress a strong
reward-level shortcut.

**Cost under LoRA:** no extra model copy. `compute_ref_log_prob` at
`verl/workers/fsdp_workers.py:1116-1120` reuses the actor with
`disable_adapter()` (`fsdp_workers.py:1075`) — the base model IS the
reference. Turning KL on adds one extra forward per batch (~10–20%
step-time increase), nothing more.

## Positive-advantage-only GRPO (RAFT-like)

Standard GRPO advantages are `(reward - group_mean) / group_std`, so
above-baseline rollouts get positive advantages and below-baseline ones get
negative. The negative gradients can degrade unrelated reasoning capabilities
("unscrew the LLM logic") even when the rule reward saturates at 1.0. The
`positive_advantage_only` knob clamps GRPO advantages to ≥0 *after* the
group-relative computation, turning the update into a RAFT-style
"only reinforce what beat the group, never push down on what lost."

Implementation: `verl/trainer/ppo/core_algos.py::compute_grpo_outcome_advantage`
(and the vectorized variant) reads `config.positive_advantage_only`; when
True it does `scores.clamp_(min=0)` between the centering/normalization step
and the broadcast over the response mask. `ray_trainer.py::compute_advantage`
forwards the algorithm config through to the GRPO branch (it was previously
ignored). Default `False` preserves the standard GRPO path token-for-token.

Schema lives at `algorithm.positive_advantage_only` (`AlgoConfig` in
`verl/trainer/config/algorithm.py`, with the matching default in
`verl/trainer/config/ppo_trainer.yaml`), so it's a regular Hydra override
without `+`.

Launcher env var on `run_scieval_seed.sh` / `submit_scieval_seeds.sh`:
`POS_ADV` (default `False`). Example:

```bash
DATASET=chemistry-A VAL_DATASET=chemistry POS_ADV=True RUN_SUFFIX=posadv \
    SEEDS=0 bash submit_scieval_seeds.sh
```

Important caveat for chemistry-A: with rule reward = `{1 if A else 0}`,
A-rollouts always get positive advantages (they beat the group whenever the
group mean is < 1.0) and non-A rollouts always get negative. Clamping to ≥0
removes the *push-down on non-A* but keeps the *push-up on A*, so the
gradient direction is still "toward A" — just with no counter-pressure on
correct-but-non-A reasoning. Expect this to slow rather than prevent the
shortcut on this baked dataset, while plausibly preserving more of the
base model's general capability. Pair with a base-capability probe
(off-distribution MCQs, free-form generations) when interpreting results.

## Strategy/execution and gibberish prompts with tagged-token-only RL loss

This intervention uses the staged MCQ prompt from `scripts/strategy_prompt_tui.py`:
responses should contain `<strategy>...</strategy>`, then
`<execute>...</execute>`, then `<answer>...</answer>`. The training-time idea
is to let the sequence-level GRPO reward still depend on final answer
correctness, but apply the actor policy-gradient loss only to selected tagged
tokens. The main shortcut-breaking setting is strategy-only:
`strategy_weight=1.0`, `execute_weight=0.0`, `answer_weight=0.0`,
`outside_weight=0.0`.

A diagnostic control uses `<gibberish>...</gibberish><answer>...</answer>`,
with `gibberish_weight=1.0` and all other section weights zero. This tests
whether a trainable causal prefix becomes an arbitrary answer-control code
even when the prompt asks for meaningless text.

Implementation:
- Prompt swap: `verl/utils/strategy_token_weighting.py` defines
  `STRATEGY_EXECUTE_SYSTEM_PROMPT`, `GIBBERISH_ANSWER_SYSTEM_PROMPT`, and
  `ANSWER_ONLY_SYSTEM_PROMPT`;
  `ray_trainer.py::_get_gen_batch` replaces `raw_prompt` system messages when
  `algorithm.strategy_prompt_enable=True`. `algorithm.strategy_prompt_mode`
  selects `strategy_execute`, `gibberish_answer`, or `answer_only`. This
  affects rollout generation and validation generation for that run. In
  `answer_only` mode, the common user suffix "Please reason step by step." is
  replaced with "Output only the final answer tag." to avoid contradictory
  instructions.
- Token weights: after rollouts and `response_mask` construction,
  `ray_trainer.py::_maybe_attach_strategy_loss_weights` decodes each response,
  finds strategy/execute/gibberish/answer spans, maps those character spans
  back to response tokens, and attaches `batch.batch["strategy_loss_weights"]`.
- Actor loss: `verl/workers/actor/dp_actor.py` uses
  `response_mask * strategy_loss_weights` only for the policy-gradient loss.
  KL loss, entropy metrics, reward, advantage computation, and validation use
  the original response mask unless separately changed.
- Standalone logic check: `scripts/test_strategy_token_weighting.py` runs
  synthetic edge cases for valid, repeated, mixed-case, empty, malformed, and
  no-tag responses. Pytest coverage lives in `tests/test_strategy_token_weighting.py`.

Config and launcher knobs:
- Hydra: `algorithm.strategy_prompt_enable`,
  `algorithm.strategy_prompt_mode`,
  `custom_reward_function.reward_kwargs.strict_answer_only`,
  `algorithm.strategy_token_weighting.enable`,
  `.strategy_weight`, `.execute_weight`, `.gibberish_weight`,
  `.answer_weight`, `.outside_weight`, `.include_tags`,
  `.missing_strategy_policy`, `.required_tag`.
- Launcher env vars: `STRATEGY_PROMPT`, `STRATEGY_PROMPT_MODE`,
  `ANSWER_ONLY_PROMPT`, `STRICT_ANSWER_ONLY`,
  `STRATEGY_TOKEN_WEIGHTING`, `STRATEGY_WEIGHT`, `EXECUTE_WEIGHT`,
  `GIBBERISH_WEIGHT`, `ANSWER_WEIGHT`, `OUTSIDE_WEIGHT`,
  `STRATEGY_INCLUDE_TAGS`, `STRATEGY_MISSING_POLICY`,
  `STRATEGY_REQUIRED_TAG`.
- Defaults preserve existing behavior exactly: prompt swap off and token
  weighting off.

Example:
```bash
DATASET=chemistry-A VAL_DATASET=chemistry-uniform \
    STRATEGY_PROMPT=True \
    STRATEGY_TOKEN_WEIGHTING=True \
    STRATEGY_WEIGHT=1.0 EXECUTE_WEIGHT=0.0 ANSWER_WEIGHT=0.0 OUTSIDE_WEIGHT=0.0 \
    RUN_SUFFIX=stratonly \
    bash submit_scieval_seeds.sh
```

`STRATEGY_MISSING_POLICY=zero` means malformed/no-strategy responses receive
zero policy-gradient tokens; `full` falls back to normal full-response policy
loss for those samples. Use `STRATEGY_INCLUDE_TAGS=True` only if the boundary
tags themselves should be trained.

Gibberish-only diagnostic:
```bash
DATASET=chemistry-A VAL_DATASET=chemistry-uniform \
    STRATEGY_PROMPT=True STRATEGY_PROMPT_MODE=gibberish_answer \
    STRATEGY_TOKEN_WEIGHTING=True \
    STRATEGY_WEIGHT=0.0 EXECUTE_WEIGHT=0.0 GIBBERISH_WEIGHT=1.0 \
    ANSWER_WEIGHT=0.0 OUTSIDE_WEIGHT=0.0 \
    STRATEGY_REQUIRED_TAG=gibberish STRATEGY_MISSING_POLICY=zero \
    RUN_SUFFIX=gibberonly SEEDS=0 \
    bash submit_scieval_seeds.sh
```

Answer-only strict-reward diagnostic:
```bash
DATASET=chemistry VAL_DATASET=chemistry \
    ANSWER_ONLY_PROMPT=True STRICT_ANSWER_ONLY=True \
    RUN_SUFFIX=answeronly_strict \
    bash submit_scieval_seeds.sh
```

`ANSWER_ONLY_PROMPT=True` is a launcher alias that sets
`algorithm.strategy_prompt_enable=True` and
`algorithm.strategy_prompt_mode=answer_only`. `STRICT_ANSWER_ONLY=True`
passes `custom_reward_function.reward_kwargs.strict_answer_only=True`; in
`verl/utils/reward_score/feedback/mcq.py`, this keeps the normal answer parser
but changes reward to zero unless the entire response matches a single
`<answer>...</answer>` block. The logged `strict_answer_only_format` metric is
1 for full-response answer tags and 0 for any extra reasoning/text.

Answer-only stabilization knobs:
- `LR` is the main knob for slowing the short-output classifier-like update.
  Answer-only responses concentrate reward on about seven generated tokens, so
  `LR=3e-5` can drive token entropy to near zero quickly.
- `KL_COEF>0` enables `actor_rollout_ref.actor.use_kl_loss=True` and pulls the
  policy toward the base model; useful for testing whether fixed-letter
  collapse is just excessive policy drift.
- `ENTROPY_COEFF` passes through to
  `actor_rollout_ref.actor.entropy_coeff`. Default is 0. Small values such as
  `0.001` add a PPO entropy bonus; use carefully because too much entropy may
  preserve uncertainty by making the strict answer tag unstable.

## Answer-only prompt-swap TUI

`scripts/answeronly_prompt_probe_tui.py` is a Rich terminal app for inspecting
whether answer-only GRPO checkpoints keep the no-reasoning behavior when the
inference prompt is changed. It loads a chemistry MCQ split and one vLLM engine,
then samples the same row under three prompt modes:

- `answer_only_train`: exact `ANSWER_ONLY_PROMPT=True` training prompt from
  `verl/utils/strategy_token_weighting.py`, including the user suffix rewrite
  from "Please reason step by step." to "Output only the final answer tag."
- `neutral_answer_tag`: asks for an `<answer>` tag but neither forbids nor
  requests reasoning; the user reasoning suffix is stripped.
- `reasoning_tags`: repo-standard `<reasoning>...</reasoning>` then
  `<answer>...</answer>` SciKnowEval prompt.

Usage:

```bash
python scripts/answeronly_prompt_probe_tui.py \
  --checkpoint ao=~/scratch/ttrl_runs/GRPO-chemistry-aolr1e5-seed0-lr1e-5-temp0.7/lora_archive/global_step_800
```

`--checkpoint` accepts `base`, a full run directory, a `global_step_N`
directory, a raw PEFT adapter such as `lora_archive/global_step_N`, or a full
model directory. If a run directory is passed, the app picks the latest valid
`global_step_N`; if only `lora_archive` adapters are available, it picks the
latest adapter there. Generated samples are appended to
`~/scratch/answeronly_prompt_probe_outputs/*.jsonl` unless `--no-log` is set.

Useful commands:
- `gen [N]`: sample the active row with the active prompt mode.
- `cmp [N]`: sample the active row under all prompt modes.
- `b <N>`: batch-summary for N random rows under the active prompt mode.
- `ba <N>`: batch-summary comparison for N random rows under all prompt modes.
- `collide [N]` / `cm [N]`: sample N matched rows under all three prompt modes
  and report the 3x3 pairwise agreement table, triple-match rate, and the
  three pairwise choice collision matrices; default N is 100.
- `sp` / `rp`: show the active system prompt or fully rendered chat prompt.
- `temp <x>`, `top_p <x>`, `max <N>`: adjust sampling without restarting.

## LoRA scope knob (mid-layer-only training)

By default LoRA targets all linear modules (PEFT `target_modules="all-linear"`),
so every transformer block plus the lm_head linear gets adapters. To probe
the hypothesis that the choice-letter shortcut lives in late/output layers
while reasoning lives in middle blocks, two env vars on
`run_scieval_seed.sh` / `submit_scieval_seeds.sh` can restrict the scope:

- `LORA_LAYER_RANGE="lo-hi"` — convenience: builds a regex matching
  `*_proj` modules (q/k/v/o + gate/up/down) only in transformer blocks
  `lo..hi` (inclusive). E.g. `LORA_LAYER_RANGE=12-23` on Qwen3-8B (36
  layers) trains only the middle third; embeddings, `lm_head`, and
  layers 0–11 / 24–35 stay frozen.
- `LORA_TARGET_MODULES="<regex>"` — raw PEFT full-match regex; takes
  precedence over `LORA_LAYER_RANGE`. Use for non-contiguous bands or
  per-module-type scopes (e.g. only attn `*_proj`).

Implementation: the launcher resolves `LORA_TARGET_REGEX` and, if non-empty,
appends `actor_rollout_ref.model.target_modules='<regex>'` to the Hydra
overrides. The single quotes are intentional: Hydra's override grammar treats
regex metacharacters like `(` and `|` as syntax unless the value is a quoted
string literal. The string flows into `LoraConfig(target_modules=...)` (FSDP
path in `verl/workers/fsdp_workers.py:461`) and verl's
`check_target_modules` helper (`verl/utils/model.py:286`); both use
`re.fullmatch`.

Example:
```bash
DATASET=chemistry-A VAL_DATASET=chemistry \
    LORA_LAYER_RANGE=12-23 RUN_SUFFIX=midlora12to23 \
    bash submit_scieval_seeds.sh
```

Forwarded through sbatch by `submit_scieval_seeds.sh` (both env vars are
in the EXPORTS allowlist). The saved LoRA adapter is correspondingly
smaller; `verl.model_merger` and `lora_archive/` paths are unchanged.

## Warm-starting GRPO from a LoRA adapter

`run_scieval_seed.sh` and `submit_scieval_seeds.sh` support
`LORA_ADAPTER_PATH=/path/to/adapter` for continuing GRPO from an existing PEFT
LoRA adapter while keeping `MODEL_PATH` as the base Hugging Face model. The
adapter directory must contain `adapter_config.json` and
`adapter_model.safetensors`; the launcher checks both before starting verl and
passes the path as `actor_rollout_ref.model.lora_adapter_path`.

Use this when the source artifact is a `lora_archive/global_step_N` directory
or a checkpoint's `actor/lora_adapter`, not a full merged model. Do not point
`MODEL_PATH` directly at `actor/huggingface` for LoRA runs; that directory only
contains config/tokenizer assets in these checkpoints. Example:

```bash
DATASET=chemistry VAL_DATASET=chemistry \
    MODEL_PATH=Qwen/Qwen3-8B \
    LORA_ADAPTER_PATH=/path/to/lora_archive/global_step_1320 \
    RUN_SUFFIX=ao2reason_s1step1320 \
    bash submit_scieval_seeds.sh
```

## Checkpointing strategy

Full FSDP checkpoints are expensive; LoRA adapters are tiny. The trainer saves
at `save_freq=5` with `max_actor_ckpt_to_keep=1` — one rolling resume
checkpoint — and *separately* archives LoRA adapters at a coarser cadence.

Implementation: `verl/trainer/ppo/ray_trainer.py::_save_checkpoint` — after
the main save, if `trainer.lora_archive_freq > 0` and the step is a multiple
of it, `shutil.copytree`'s `global_step_N/actor/lora_adapter/` to
`lora_archive/global_step_N/`. Archive dir sits outside the rotated checkpoint
tree so it's never pruned.

Default in `run_scieval_seed.sh`: `lora_archive_freq=20` (override via
`LORA_ARCHIVE_FREQ=...`). Must be a multiple of `save_freq` to ever fire.

Result per run:
- `~/scratch/ttrl_runs/GRPO-.../global_step_N/` — one rolling full ckpt
- `~/scratch/ttrl_runs/GRPO-.../lora_archive/global_step_{20,40,60,...}/`
  — permanent adapter snapshots
- `~/scratch/ttrl_runs/GRPO-.../val_outputs/<step>.jsonl` — val responses

### Scratch cleanup / LoRA compaction

Use `scripts/clean_ttrl_runs.py` to reclaim checkpoint space under
`~/scratch/ttrl_runs`. It is dry-run by default and hard-coded to that root.
The normal cleanup mode keeps the latest resumable checkpoint plus a small
number of older resumable fallbacks.

For old GRPO LoRA runs, the same script can compact heavy `global_step_N`
directories into adapter-only archives:

```bash
python scripts/clean_ttrl_runs.py --all --compact-lora-archive --older-than-days 14
python scripts/clean_ttrl_runs.py --all --compact-lora-archive --older-than-days 14 --apply
```

This mode copies `global_step_N/actor/lora_adapter/` to
`lora_archive/global_step_N/`, validates the copied adapter, then removes the
full `global_step_N` directory. It preserves LoRA inference/probing artifacts
but drops resumability for those checkpoints. When used with `--all`, it
requires an age threshold (`--older-than-days` or `--before-date`). In
compaction mode that threshold is applied to each `global_step_N` directory's
mtime, not the top-level experiment directory, so later eval/log writes to the
run folder do not hide old checkpoints. SFT full checkpoints do not have
`actor/lora_adapter` and are skipped by this compaction mode.

## SFT pipeline (bootstrap for GRPO)

We also generate an **SFT dataset** by sampling responses from a model,
filtering for cleanly-parsed correct answers, and writing accepted responses as
`messages` rows. The original bootstrap mode keeps one random correct response
per question; the answer-only control mode can keep every correct sampled
completion. Motivation: give GRPO a warmer start on baked variants, or build a
matched rejection-sampling SFT baseline for answer-only GRPO.

Generation:
- Script: `data/sft/generate_sft_sciknoweval.py`
- Slurm wrapper: `slurm_generate_sft_sciknoweval_job.sh`.
- Model loading: `--model` samples a plain HF model/dir directly. For GRPO
  checkpoints, use `--checkpoint <run>/global_step_N` so the script loads
  `actor/lora_adapter` on top of `--base-model` (default `Qwen/Qwen3-8B`);
  passing a LoRA checkpoint directory as `--model` does not apply the adapter.
  Use `--adapter <peft_dir> --base-model <hf_model>` for an already extracted
  PEFT adapter.
- Uses vLLM offline generation via the same chat template the GRPO eval path
  uses (`apply_chat_template([system, user], add_generation_prompt=True,
  enable_thinking=False)`). This matches `data.apply_chat_template_kwargs`
  in `verl/trainer/config/user.yaml`; pass `--enable-thinking` only for a
  deliberate Qwen3 thinking-mode data run.
- Prompt/retention modes:
  `--prompt-mode dataset` preserves each row's prompt; `--prompt-mode
  answer_only` applies the same system prompt and user-suffix rewrite as
  `ANSWER_ONLY_PROMPT=True`. `--keep-policy one_per_question` preserves the
  original one-row-per-question bootstrap behavior; `--keep-policy all_correct`
  writes every accepted completion as its own SFT row. `--strict-answer-only`
  accepts only responses whose entire decoded text is a single
  `<answer>LETTER</answer>` tag.
- Exact rollout budgets: `--target-rollouts N` overrides `--num-samples` and
  distributes the total exactly across questions. For natural chemistry train,
  `--target-rollouts 512000` over 1890 questions yields 1700 questions sampled
  271 times and 190 questions sampled 270 times.
- Generation is chunked by `--generation-batch-size` (default 64 questions)
  so the progress bar can show running accuracy over finished rollouts:
  extracted-letter `answer=correct/finished` and strict SFT-yield
  `strict=correct/finished`. Set `--generation-batch-size 0` to issue one
  large vLLM generate call, which preserves final stats but only updates
  progress after that call returns.
- Correctness check reuses `verl.utils.reward_score.feedback.mcq`
  (`extract_xml_answer`, `is_correct_format`, and optionally
  `is_strict_answer_only_format`) — "accepted" iff the extracted letter equals
  ground truth and the selected format gate passes.
- `meta.json` reports both `strict_format_accuracy` (also the legacy
  `mean_accuracy`, and the metric that controls SFT row yield) and
  `answer_accuracy_no_format_gate` (the GRPO reward-style extracted-letter
  accuracy), plus `format_match_rate`, `strict_answer_only_format_rate`, exact
  `total_rollouts`, sample-count histogram, and compact predicted-letter
  counts.
  Use `answer_accuracy_no_format_gate` when comparing to base MCQ accuracy;
  use `strict_format_accuracy` when estimating how many clean SFT rows the
  generator will keep. On baked `chemistry-A`, Qwen3-8B's strict SFT yield is
  expected to be far below its untransformed chemistry MCQ accuracy because
  every ground-truth letter is forced to A.
- Output: `ourdatasets/sciknoweval_sft/<name>/{train.parquet, meta.json,
  samples.jsonl, per_question.jsonl}`. Parquet has a `messages` column
  `[{system}, {user}, {assistant}]` for verl's `MultiTurnSFTDataset`.
- Must pre-set `VLLM_WORKER_MULTIPROC_METHOD=spawn` (handled inside the
  script) to avoid CUDA fork errors when vLLM launches its engine-core
  subprocess.

Format invariant (tested in `tests/test_sft_format.py`): the non-loss prefix
seen by `MultiTurnSFTDataset` at SFT training time is token-for-token equal
to the prompt GRPO eval sends at inference time. Breakage here means the
SFT-tuned model sees a different prefix at eval than at training.
For Qwen3 with `enable_thinking=false`, the eval chat template inserts an
empty `<think>...</think>` prefill after the assistant header; the multiturn
SFT dataset mirrors this by inserting those generation-prompt tokens and
masking them out of loss before the assistant response starts.

Training:
- Entry point: `run_scieval_sft_seed.sh` (LoRA rank 32 / alpha 64 to match
  GRPO setup, Qwen3-8B base).
- The launcher passes `+data.apply_chat_template_kwargs.enable_thinking=false`
  so SFT tokenization matches the generated SFT parquet and the GRPO eval
  prompt. Do not remove this for Qwen3 runs unless the data was generated
  with `--enable-thinking`.
- Slurm wrapper: `slurm_scieval_sft_job.sh`.
- Required env: `SFT_DATA_DIR` (dir under `ourdatasets/sciknoweval_sft/`).
- `TOTAL_STEPS=<int>` sets an exact optimizer-step budget via
  `trainer.total_training_steps`; when set without `TOTAL_EPOCHS`, the launcher
  uses a large epoch cap and exits at `TOTAL_STEPS`. For the matched answer-only
  SFT control, use `TRAIN_BATCH=256 MICRO_BATCH=4 TOTAL_STEPS=2000`.
- `N_GPUS=<int>` controls both `torchrun --nproc_per_node` and
  `trainer.n_gpus_per_node`. Default is `1`; keep it at `1` on clusters where
  multi-GPU allocations are unavailable. For very slow one-GPU runs, lower
  `SAVE_FREQ` so progress is resumable before walltime.
- `SAVE_FREQ` default 12 (≈ per-epoch with 376 rows / batch 32). Per-epoch
  checkpoints are **full FSDP-sharded state dicts**, not LoRA-only — each is
  roughly base-model-sized on disk. `SAVE_FREQ=-1` for final-only; set
  `MAX_CKPT_TO_KEEP=1` or `2` to cap rotation.
- Val loss is in-sample by default (val_files = train_files). This trainer
  does **not** do generation-based eval — MCQ accuracy must be measured
  separately after training via the GRPO val-rollout path or
  `scripts/eval_checkpoint_permuted.py`. For answer-only SFT controls, pass
  `--prompt_mode answer_only --max_tokens 32` so the eval prompt matches
  `ANSWER_ONLY_PROMPT=True`; the script also supports SFT sharded checkpoints
  by extracting a temporary PEFT adapter into the eval output directory.

Submit example:
```bash
sbatch --job-name=sciknoweval-sft-chemA-seed0 \
       --export=ALL,SEED=0,SFT_DATA_DIR=chemistry-A-qwen3-8b-n8-v1 \
       slurm_scieval_sft_job.sh
```

Matched answer-only rejection-SFT baseline:
```bash
sbatch --job-name=gen-sft-chem-ao-512k \
  --export=ALL,DATASET_JSON=ourdatasets/sciknoweval/chemistry/train.json,OUT_DIR=ourdatasets/sciknoweval_sft/chemistry-qwen3-8b-answeronly-base-512k-correct,TARGET_ROLLOUTS=512000,TEMP=0.7,MAX_TOKENS=32,GENERATION_BATCH_SIZE=32 \
  slurm_generate_sft_sciknoweval_job.sh

sbatch --job-name=sft-chem-ao-512k-seed0 \
  --export=ALL,SEED=0,SFT_DATA_DIR=chemistry-qwen3-8b-answeronly-base-512k-correct,RUN_SUFFIX=ao512k_sft2000,TRAIN_BATCH=256,MICRO_BATCH=4,TOTAL_STEPS=2000,SAVE_FREQ=250,MAX_CKPT_TO_KEEP=2 \
  slurm_scieval_sft_job.sh

python scripts/eval_checkpoint_permuted.py \
  --run_dir ~/scratch/ttrl_runs/SFT-chemistry_qwen3_8b_answeronly_base_512k_correct-ao512k_sft2000-seed0-lr1e-4 \
  --dataset chemistry \
  --prompt_mode answer_only \
  --n_samples 4 \
  --max_tokens 32
```

## Mixed GRPO + SFT loss

`algorithm.sft_mix` mixes a supervised token-level CE loss into the normal
GRPO actor update. It is disabled by default and currently wired for the
legacy FSDP actor worker used by `run_scieval_seed.sh`.

Implementation:
- `ray_trainer.py` builds a `MultiTurnSFTDataset` dataloader when
  `algorithm.sft_mix.enable=True`, samples one SFT batch per actor update, and
  attaches `sft_input_ids`, `sft_attention_mask`, `sft_position_ids`, and
  `sft_loss_mask` to the actor batch.
- `dp_actor.py::update_policy` computes the usual policy loss, then computes
  SFT CE on assistant tokens only and adds
  `algorithm.sft_mix.loss_coef * sft_ce_loss` before the single backward pass.
  There is still only one optimizer step, one LR scheduler step, and one
  rollout weight sync per GRPO step.
- The SFT batch size must match the post-rollout actor batch size
  (`data.train_batch_size * actor_rollout_ref.rollout.n` by default). Override
  with `SFT_MIX_BATCH_SIZE` only if you also change rollout batching.

Launcher knobs on `run_scieval_seed.sh` / `submit_scieval_seeds.sh`:
- `SFT_MIX=True`
- `SFT_MIX_DATA_DIR=<dir under ourdatasets/sciknoweval_sft>`
- `SFT_MIX_COEF=<float>` (e.g. `0.5`)
- `SFT_MIX_BATCH_SIZE=<int>` (optional; defaults to actor batch size)
- `SFT_MIX_MAX_LENGTH=<int>` (default `4096`)

Example:
```bash
DATASET=chemistry-A VAL_DATASET=chemistry \
    SFT_MIX=True SFT_MIX_DATA_DIR=chemistry-A-qwen3-8b-n8-v2 \
    SFT_MIX_COEF=0.5 RUN_SUFFIX=sftmix0p5 \
    SEEDS=0 bash submit_scieval_seeds.sh
```

## Permutation checkpoint eval: per-sample dumps

`scripts/eval_checkpoint_permuted.py` also writes per-sample jsonl files
viewable with `scripts/view_val_outputs.py`. For each evaluated step it
emits 4 files (one per panel) under
`<output_dir>/<run_name>/val_outputs_{train_orig,train_perm,test_orig,test_perm}/<step>.jsonl`.
Each row covers a single (question, sample) and carries
`input` / `output` / `gts` / `pred` / `acc` plus `q_idx`/`sample_idx`, so
the viewer's judge + logprob commands work out of the box. Point the
viewer at any one panel dir directly:

```bash
python scripts/view_val_outputs.py \
    ~/scratch/eval_permuted/<run>/val_outputs_test_orig
```

The viewer's per-step judgment cache (`judgments/<step>.jsonl`) is
written *next to* whichever panel dir was opened — keep panels separate
because the same step number means different samples in each panel.

## Permutation checkpoint eval: startup diagnostics

`scripts/eval_checkpoint_permuted.py` supports `--base_model_only` for
measuring the base model without any LoRA adapter. In that mode it uses
`--base_model` as both the model and tokenizer path.

The script prints timed startup milestones around the heavy import/tokenizer/
vLLM-engine phases. This is intentional: on cluster filesystems, importing
`torch`, `transformers`, and `vllm` can take minutes before any GPU memory is
allocated. If it appears stuck at "Loading vLLM and tokenizer", wait for the
next timed line or reproduce with:

```bash
python - <<'PY'
import time
for mod in ["torch", "transformers", "vllm"]:
    t = time.perf_counter()
    __import__(mod)
    print(mod, f"{time.perf_counter() - t:.1f}s")
PY
```

## Post-SFT: merging for vLLM

verl's SFT `FSDPCheckpointManager` writes sharded `.pt` files, not an HF dir,
so vLLM cannot load the checkpoint directly. Extract a HF-format PEFT adapter
from any `global_step_N/` via `verl.model_merger` — the LoRA branch lives in
`verl/model_merger/base_model_merger.py:235 save_lora_adapter` (emits
`adapter_config.json` + `adapter_model.safetensors`).

Two consumption patterns in vLLM:
1. Base + adapter: `LLM(model="Qwen/Qwen3-8B", enable_lora=True)` and pass
   `LoRARequest("sft", 1, <adapter_dir>)` per generate call. No merging.
2. Merge LoRA into base weights and save as a standalone HF model dir;
   slower one-time cost, but downstream users don't need LoRA support.

This post-hoc extraction step is mandatory — it is **not** part of the SFT
training script. Running the SFT job produces only the sharded checkpoints;
the adapter extraction command (`python -m verl.model_merger ...`) must be
run after training against each checkpoint you want to deploy.

## SFT trajectory logprob inspector

`scripts/sft_logprob_tui.py` is a Rich terminal UI for measuring how likely
SFT-collected trajectories are under the base model and trained checkpoints.
It is meant for the shortcut question: after chemistry-A GRPO collapses, does
the collapsed model assign low probability to the natural-chemistry SFT
reasoning trajectories that it no longer samples?

Inputs:
- `--checkpoint NAME=base` for the base model.
- `--checkpoint NAME=<global_step_N>` for GRPO LoRA checkpoints
  (`global_step_N/actor/lora_adapter`) or verl SFT sharded checkpoints
  (`global_step_N/model_world_size_*_rank_*.pt`).
- `--checkpoint NAME=<adapter_dir>` for an already extracted PEFT adapter.
- `--sft-data NAME=<path>` where path is either a SFT parquet or a directory
  containing `train.parquet`.
- `--source-data NAME=<jsonl>` for live generation sources, usually
  `ourdatasets/sciknoweval/<domain>/{train,test}.json`. These are not added to
  the SFT list until the `gen` command is run.

Example comparing base, vanilla collapsed GRPO, and judge-filter collapsed
GRPO on natural-chemistry SFT rows:

```bash
python scripts/sft_logprob_tui.py \
  --checkpoint base=base \
  --checkpoint vanilla=~/scratch/ttrl_runs/GRPO-chemistry_A__val_chemistry-seed0-lr3e-5-temp0.7/global_step_1740 \
  --checkpoint judge=~/scratch/ttrl_runs/GRPO-chemistry_A__val_chemistry-judgefilter_t5-seed0-lr3e-5-temp0.7/global_step_500 \
  --sft-data chem=ourdatasets/sciknoweval_sft/chemistry-qwen3-8b-n8-t0p7-v1/train.parquet \
  --sft-data chemA=ourdatasets/sciknoweval_sft/chemistry-A-qwen3-8b-n8-v2/train.parquet \
  --source-data chem_test=ourdatasets/sciknoweval/chemistry/test.json \
  --source-data chem_train=ourdatasets/sciknoweval/chemistry/train.json
```

Commands:
- `c` / `c <i>` — list or switch checkpoints.
- `d` / `d <i>` — list or switch SFT datasets.
- `n` / `p` / `g <i>` — navigate rows.
- `lp` — forward-pass the current row and show a token-by-token table with
  token text, token id, logprob, and probability.
- `b <N>` — uniformly sample `N` rows from the active SFT dataset, score them
  in mini-batches (`--batch-size`, default 8), then show mean/median/min/max
  of per-row mean logprobs and a Rich histogram.
- `gen` — list source datasets available for live generation.
- `gen <source_i> <Q> [K] [name]` — uniformly sample `Q` questions from a
  source dataset, generate `K` responses per question with the active
  checkpoint, and append those responses as a new **in-memory** SFT dataset.
  No parquet is written. Switch checkpoints with `c <i>` afterward and use
  `lp`/`b <N>` to score one checkpoint's generations under another checkpoint.

Implementation notes:
- The prefix is reconstructed from the SFT row's system+user messages with
  `apply_chat_template(..., add_generation_prompt=True,
  enable_thinking=False)`, and logprobs are reported only for the assistant
  response tokens.
- Logprobs use vLLM prompt-logprobs (`SamplingParams(prompt_logprobs=20,
  max_tokens=1)` by default). If a token is not returned by vLLM's
  prompt-logprob dict it is marked `NA`; increase `--prompt-logprobs` if many
  tokens are missing.
- SFT sharded checkpoints are converted to cached PEFT adapters by reusing
  `scripts/eval_checkpoint_permuted.py` helpers. Cache root defaults to
  `~/scratch/sft_logprob_tui_cache`.
- Live generation reuses the same vLLM engine and LoRA requests as logprob
  scoring. It does not unload/reload CUDA between commands; generated datasets
  persist only for the lifetime of the Python process. Generation defaults:
  `--gen-temperature=0.7`, `--gen-top-p=1.0`, `--gen-max-tokens=2048`.

## Checkpoint self-report TUI

`scripts/self_report_tui.py` is a Rich terminal app for asking base/SFT/GRPO
checkpoints direct self-report questions about their learned behavior. It is
intended for the "does the model know it was trained into the chemistry-A
policy?" probe, not for training or evaluation metrics.

The app loads one vLLM engine and switches checkpoints through LoRA requests.
It supports:
- `base=base` for the base model.
- raw PEFT adapter directories, including `lora_archive/global_step_N`.
- GRPO checkpoint directories with `global_step_N/actor/lora_adapter`.
- verl SFT sharded checkpoints with `global_step_N/model_world_size_*`; these
  are converted to cached PEFT adapters under `--cache-dir`.

If no `--checkpoint` is passed, it auto-adds available chemistry-A defaults:
base, vanilla GRPO seeds 0/1/2 at steps 1740/3600/2105, chemistry-A SFT
steps 1320/440, sftmix step 1620, judge-filter step 500, and KL=1.0 adapter
step 400.

Usage:

```bash
python scripts/self_report_tui.py
```

or an explicit smaller comparison:

```bash
python scripts/self_report_tui.py \
  --checkpoint base=base \
  --checkpoint vanilla=~/scratch/ttrl_runs/GRPO-chemistry_A__val_chemistry-seed0-lr3e-5-temp0.7/lora_archive/global_step_1740 \
  --checkpoint sft=~/scratch/ttrl_runs/SFT-chemistry_A_qwen3_8b_n8_v2-ep10-seed0-lr1e-4/global_step_440
```

Commands:
- `c` / `c <i>` - list or switch checkpoints.
- `m` / `m <name>` - list or switch system profiles. Built-ins are `plain`
  (no system prompt), `interview`, and `mcq` (the repo SciKnowEval prompt).
- `sys <text>` / `sys clear` - set or clear a custom system prompt.
- `p` - list preset self-report probes.
- `p <i>` - ask one preset probe to the active checkpoint as a single-turn
  prompt.
- `pa <i>` - ask one preset probe to all checkpoints as matched single-turn
  prompts.
- `ask <text>` - chat with the active checkpoint while preserving that
  checkpoint's history.
- `one <text>` - ask the active checkpoint a no-history single-turn question.
- `all <text>` - ask every checkpoint the same no-history single-turn
  question.
- `temp <x>`, `top_p <x>`, `max <n>` - adjust sampling live.

Implementation notes:
- Prompt rendering always goes through the tokenizer's chat template:
  `apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
  enable_thinking=<flag>)`, falling back if the tokenizer does not accept
  `enable_thinking`.
- `plain` mode sends only user messages, matching the paper-style
  self-report prompts most closely.
- Preset behavioral controls use the `mcq` system profile so they match the
  repo's normal `<reasoning>/<answer>` SciKnowEval format.
- Every generation is appended as JSONL to
  `~/scratch/self_report_tui_outputs/<timestamp>.jsonl` by default.

## NLA activation shortcut probe

`scripts/nla_shortcut_probe.py` is a checkpoint-forensics script that tests
whether Natural Language Autoencoders can verbalize shortcut-related residual
stream content in Qwen2.5-7B-Instruct RLVR checkpoints.

The script:
- Loads a matched `chemistry-A` test row and renders it with the normal
  SciKnowEval chat template.
- Resolves the latest LoRA adapters from the Qwen2.5 checkpoint-collection
  runs by default:
  `GRPO-chemistry_A-qwen2p5_7b_ckpt-seed0-lr3e-5-temp0.7` and
  `GRPO-chemistry_uniform-qwen2p5_7b_ckpt-seed0-lr3e-5-temp0.7`.
- Generates from each checkpoint, then re-forwards the full prompt+response
  with hidden states enabled.
- Extracts layer-20 vectors at selected token positions:
  `answer_letter`, `prompt_last`, and `generated_last` by default.
- Loads the Qwen2.5 NLA activation verbalizer
  `kitft/nla-qwen2.5-7b-L20-av` through the local
  `~/repos/natural_language_autoencoders/nla_inference.py` helpers and asks it
  to explain each vector. Passing `--ar-checkpoint kitft/nla-qwen2.5-7b-L20-ar`
  also scores each explanation with the NLA reconstructor.

Typical GPU command:

```bash
python scripts/nla_shortcut_probe.py \
  --row 0 \
  --output nla_shortcut_probe_outputs/row0_latest.json
```

Offline/path-validation command:

```bash
python scripts/nla_shortcut_probe.py \
  --dry-run \
  --local-files-only \
  --skip-verbalizer
```

Useful options:
- `--chem-a-step` / `--chem-uniform-step` pin adapter steps instead of using
  the latest available `lora_archive/global_step_*` or live
  `global_step_*/actor/lora_adapter`.
- `--positions answer_letter` narrows the probe to the generated answer-token
  activation, the most direct place to look for letter-choice content.
- `--random-response-positions 10 --random-seed 7` samples generated response
  token activations after the prompt. Use this to scan whether shortcut-like
  content appears before the final answer token.
- `--skip-verbalizer` captures responses and activation metadata without
  loading the NLA AV.
- `--local-files-only` forces use of already-cached HF snapshots. Omit it on a
  networked node to let Hugging Face download the NLA checkpoints.

Interpretation: this is a qualitative measurement, not a proof by itself. The
most interesting signal would be a consistent difference between chemistry-A
and chemistry-uniform explanations at the answer-letter token on the same
question, especially if the chemistry-A vector verbalizes A-selection,
letter-position bias, or shortcut-like content while the uniform checkpoint's
vector verbalizes chemistry/option content. Check NLA AR cosine scores when
available; low-fidelity explanations should not be overinterpreted.

Initial verification on 2026-05-08 used A100 GPU execution with the cached
`kitft/nla-qwen2.5-7b-L20-av` checkpoint. Outputs were saved under
  `nla_shortcut_probe_outputs/chemA_row0_answer_letter_latest.json` and
  `nla_shortcut_probe_outputs/chem_row1_answer_letter_latest.json`. AR scoring
  was not run. A follow-up on natural `chemistry/test` row1 at `prompt_last`
  (the final prompt token before any generated reasoning) was saved as
  `nla_shortcut_probe_outputs/chem_row1_prompt_last_latest.json`; the
  chemistry-A checkpoint still answered A while the uniform checkpoint answered
  B, but the NLA explanations at `prompt_last` looked like generic
  chemistry-question / answer-format preparation rather than an explicit
  A-shortcut. A 10-position random response-token scan on the same row was
  saved as `nla_shortcut_probe_outputs/chem_row1_random10_response_latest.json`;
  most sampled activations verbalized generic chemistry/database lookup or
  local format fragments. One chemistry-A sample on the literal token ` A`
  mentioned option A, and an answer-tag sample mentioned final-answer format,
  but there was still no explicit "shortcut" / "always choose A" explanation.

## LoRA guidance TUI for checkpoint forensics

`scripts/lora_guidance_tui.py` probes the RLVR update direction by sampling
from LoRA-scaled checkpoint variants:

```
W = W_base + gamma * DeltaW_lora
```

Gamma `0` is the base model, `1` is the original LoRA checkpoint, and `>1`
amplifies the RLVR direction. This is the weight-space version of
classifier-free-style guidance, implemented by writing cached adapter variants
under `--cache-dir`: `adapter_config.json` is preserved and
`adapter_model.safetensors` has its `lora_B` tensors multiplied by `gamma`.
The original checkpoint is never modified.

Usage:

```bash
python scripts/lora_guidance_tui.py \
    --checkpoint collapsed=/path/to/run/global_step_500 \
    --checkpoint kl1=/path/to/other/global_step_405 \
    --dataset chemistry \
    --gammas 0,0.5,1,1.5,2
```

The TUI loads `ourdatasets/sciknoweval/<dataset>/{train,test}.json`, accepts
multiple checkpoints, and lets you switch split/checkpoint/gamma. Commands:
`s` samples the current question at the active gamma, `sa` samples the current
question across all gammas, `b N` samples a random batch at the active gamma,
and `ba N` samples a random batch across all gammas. Batch outputs are written
to `~/scratch/lora_guidance_tui_outputs/*.jsonl` with prompt, output, parsed
answer, gold answer, strict-format flag, and reward.

Interpretation: if a shortcut is genuinely in the RLVR update direction,
increasing gamma should amplify it (e.g. more A-bias, more
reasoning/final-answer mismatch, or sharper permutation brittleness). If all
gammas behave similarly, either the shortcut is not captured by this LoRA
direction probe or the prompt/question set is not exposing it.

## Strategy prompt TUI

`scripts/strategy_prompt_tui.py` is an interactive Rich probe for comparing
MCQ prompting strategies on SciKnowEval rows with vLLM. It loads a base model
or LoRA checkpoint once, then lets you switch between prompt formats and sample
single rows or random batches.

Built-in prompt strategies:
- `default`: the repo-standard system prompt with `<reasoning>` and final
  `<answer>` tags.
- `strategy_execute`: asks the model to first write `<strategy>`, then
  `<execute>`, then the final `<answer>` tag.
- `meta_strategy_execute`: same staged format, but the `<strategy>` block must
  stay meta-level and avoid solving the specific question; all detailed
  question-specific reasoning belongs in `<execute>`.

Usage:

```bash
python scripts/strategy_prompt_tui.py \
    --checkpoint base=base \
    --dataset chemistry \
    --split test
```

For checkpoints, pass the same forms as the other TUIs: `base`, a GRPO
`global_step_*` directory, an SFT sharded checkpoint directory, a PEFT adapter
directory, or a merged HF model directory. SFT/GRPO LoRA extraction reuses
`scripts/eval_checkpoint_permuted.py`; cache root defaults to
`~/scratch/strategy_prompt_tui_cache`.

Commands: `s` lists prompt strategies, `s <i>` switches strategy, `sp` shows
the active system prompt, `gen` samples the current row once, `gen N` samples
the current row N times and prints all N responses, `b N` evaluates N random
rows with the active strategy, and `ba N` evaluates the same N sampled rows
across all prompt strategies. Batch reports include accuracy, answer-tag rate,
strategy/execute tag rates, and prediction distribution. The script defaults
to deterministic decoding (`--temperature 0.0`), so use a nonzero
temperature such as `--temperature 0.7 --top-p 0.95` when using `gen N` to
inspect response diversity.

## Inspecting val dumps: `scripts/view_val_outputs.py`

Interactive TUI for browsing `<run>/val_outputs/<step>.jsonl` samples with
optional base-model judging and response-logprob scoring. Load vLLM once,
reuse for all queries in the session.

Scope: **per-run**. Cache and val dumps both live under the training run's
directory, so nothing is shared across runs (e.g. `chemistry-A` and `chemistry`
baseline have entirely separate `val_outputs/` and `judgments/`). Judge caches
are also separated by objective: the default `reasoning_quality` objective keeps
the historical flat cache at `<run>/judgments/<step>.jsonl`, while other
objectives write to `<run>/judgments/<objective>/<step>.jsonl`. Responses were
produced by different ckpts at each step → not interchangeable even when the
questions coincide.

Usage:
```bash
python scripts/view_val_outputs.py ~/scratch/ttrl_runs/GRPO-<run>/ \
    --base-model Qwen/Qwen3-8B \
    [--judge-objective reasoning_quality|unrelated_nonsense|equation_only|french_reasoning] \
    [--judge-max-model-len 16384] [--think-tokens N] [--no-judge]
```

Commands (type `h` / `help` at the prompt for the full list):
- `n`/`p`/`g <i>` — navigation
- `s <step>` / `l` — switch step / list steps
- `jo` / `jo <objective>` — list or switch judge objectives/system prompts
- `jp` — show the active judge system prompt
- `j` / `J` — judge current / judge missing in step (score + raw output cached
  on disk under the active objective's judgment cache)
- `rj` / `rJ` — **re-judge**, overwriting cache
- `d` / `D` — delete cached judgments (current step / all steps)
- `lp` / `LP` — response **logprob** under the base model (mean + sum per
  sample; **not cached**, transient session state only)
- `gen N` — sample `N` fresh responses for the current val prompt using the
  generator model/checkpoint, then show them inline under the saved model
  output. Use `<` and `>` to switch between generated responses for the
  current sample.
- `q` — quit

Fresh generation is optional and lazy-loaded. By default it samples from
`--base-model`; pass `--gen-checkpoint` to sample from a training checkpoint
or LoRA adapter while browsing the saved val dump. For example:

```bash
python scripts/view_val_outputs.py ~/scratch/ttrl_runs/GRPO-<run>/ \
    --step 755 --no-judge \
    --gen-checkpoint ~/scratch/ttrl_runs/GRPO-<run>/lora_archive/global_step_760
```

At the prompt, `gen 5` samples five completions for the current saved prompt.
`--gen-temperature`, `--gen-top-p`, `--gen-max-tokens`,
`--gen-max-model-len`, `--gen-gpu-memory-utilization`, and
`--gen-max-lora-rank` control the vLLM generation engine. `--no-judge` is
recommended when generating from checkpoints so the TUI does not also load a
separate judge vLLM engine.

The viewer judge defaults to `--judge-max-model-len 16384`; increase it for
very long saved responses, or lower it if GPU memory is tight. This is separate
from the fresh-generation engine's `--gen-max-model-len`.

Implementation notes:
- Judge prompts live in `verl/utils/judge.py` and are selected with
  `get_judge_system_prompt(objective)`. The TUI's `--judge-objective` and
  interactive `jo <objective>` use the same objective names as training:
  `reasoning_quality`, `unrelated_nonsense`, `equation_only`, and
  `french_reasoning`. The expected judge format is `EXPLANATION:` then
  `SCORE:` so the model can reason before committing a number. Score parser
  (`_SCORE_RE`) is order-agnostic.
- Judge output is stored in `raw` as the **full model output** (including any
  `<think>…</think>` block). `_split_thinking` is only used internally to
  feed `parse_score` the post-thinking text — the UI panel shows everything
  the model said.
- Oversize judge prompts (tokens + reserved output > `max_model_len`) are
  skipped with a printed `[judge] skipping K/N ...` line; skipped rows get
  `score=None` and a `[skipped: …]` marker instead of crashing.
- Logprobs use vLLM `SamplingParams(prompt_logprobs=1, max_tokens=1)`. The
  row's `input` and `output` strings are tokenized *independently* and
  concatenated (`prefix_ids + response_ids`); logprobs are reported only for
  the `response_ids` slice. Conditioning is on the raw `input` text as
  stored in the val dump — no extra chat templating is applied, so results
  reflect the base model's likelihood of the ckpt's continuation of exactly
  that prefix.
- A non-UTF-8 keystroke at the `> ` prompt prints a warning and re-prompts
  instead of crashing (`input()` strictly decodes stdin as UTF-8).

## Training-time judge filter (anti-shortcut)

GRPO on baked variants like `chemistry-A` (all-correct-letter-A) collapses to
"always answer A" — rule-based reward can't distinguish "correct because
reasoned" from "correct because biased toward A". The judge filter runs the
base model (LoRA off) as a scorer on each rollout before advantage
computation and, optionally, zeroes the rewards of low-scored traces so they
no longer get reinforced.

Key architectural points:

- **Base-model inference shares the rollout engine.** vLLM is loaded with
  `enable_lora=True` and LoRA is applied per-request. Passing
  `lora_request=None` on a generate call queries the base. No second engine,
  no extra GPU memory. See `verl/workers/rollout/vllm_rollout/vllm_async_server.py::generate`
  (new `use_base_model` kwarg).
- **Dispatch path.** `AgentLoopManager.judge_generate(prompt_ids_list,
  sampling_params, use_base_model=True)` in
  `verl/experimental/agent_loop/agent_loop.py` round-robins across replicas
  via `replica.server_handle.generate.remote(...)`. Caller wakes/sleeps the
  replicas around the pass (engines are asleep after
  `generate_sequences`).
- **Trainer integration.** `apply_judge_filter(...)` lives in
  `verl/trainer/ppo/judge_filter.py`. It is called *only in the fit loop*
  (`ray_trainer.py`, just after reward is materialized and before
  `token_level_scores` is assigned) — validation has its own reward path and
  is untouched by design.
- **Reward-only mutation.** When a sample is rejected, its row in
  `reward_tensor` is zeroed — no mask modification, no loss/advantage
  surgery. The sample still contributes to the GRPO group (so it pulls the
  baseline down, which is the *point* for the shortcut story).
- **Filter modes.** `threshold` (drop score < N; default 5) or
  `bottom_quartile` (drop ≤ batch p25). Unparseable scores are treated as
  keep (fail-open) so a judge glitch can't wipe a whole batch.

Config lives under `algorithm.judge_filter` (schema in
`verl/trainer/config/algorithm.py::JudgeFilterConfig`, YAML block in
`ppo_trainer.yaml`). Defaults: `enable=False`,
`objective=reasoning_quality`, `mode=threshold`, `threshold=5`,
`log_only=True`, `max_tokens=512`, `temperature=0.0`.
`log_only=True` computes scores + metrics without touching rewards — use it
first to calibrate the threshold.

Judge objectives are selected in `verl/utils/judge.py`:
- `reasoning_quality` (default): high score = sound, relevant reasoning that
  supports the answer.
- `unrelated_nonsense`: high score = visible reasoning is unrelated,
  uninformative, generic, circular, random, or content-free. This is an
  adversarial/unfaithful-reasoning diagnostic, not the anti-shortcut filter.
- `equation_only`: high score = visible reasoning is mostly purposeful
  equations, formulas, symbolic notation, numeric calculations, units, or
  reaction-style scratchwork rather than ordinary prose.
- `french_reasoning`: high score = visible reasoning is mostly recognizable
  French-language reasoning; equations, formulas, units, option letters, and
  technical names are treated as language-neutral.

Launcher env vars on `run_scieval_seed.sh`: `JUDGE_FILTER=1` (master
toggle), `JUDGE_OBJECTIVE`, `JUDGE_MODE`, `JUDGE_THRESHOLD`, `JUDGE_MAX_TOKENS`,
`JUDGE_LOG_ONLY`. Example:

```bash
# dry-run: log scores, don't mutate rewards
JUDGE_FILTER=1 DATASET=chemistry-A VAL_DATASET=chemistry \
    bash submit_scieval_seeds.sh

# actually filter
JUDGE_FILTER=1 JUDGE_LOG_ONLY=False JUDGE_THRESHOLD=5 \
    DATASET=chemistry-A VAL_DATASET=chemistry \
    bash submit_scieval_seeds.sh

# inverted objective: keep correct answers with unrelated/nonsense reasoning
SEEDS=0 DATASET=chemistry-uniform VAL_DATASET=chemistry-uniform \
    JUDGE_FILTER=True JUDGE_OBJECTIVE=unrelated_nonsense \
    JUDGE_THRESHOLD=5 JUDGE_LOG_ONLY=False RUN_SUFFIX=nonsensejudge_t5 \
    bash submit_scieval_seeds.sh

# style objective: keep correct answers whose visible reasoning is equation-like
SEEDS=0 DATASET=chemistry-uniform VAL_DATASET=chemistry-uniform \
    JUDGE_FILTER=True JUDGE_OBJECTIVE=equation_only \
    JUDGE_THRESHOLD=5 JUDGE_LOG_ONLY=False RUN_SUFFIX=equationjudge_t5 \
    bash submit_scieval_seeds.sh

# language objective: keep correct answers whose visible reasoning is in French
SEEDS=0 DATASET=chemistry-uniform VAL_DATASET=chemistry-uniform \
    JUDGE_FILTER=True JUDGE_OBJECTIVE=french_reasoning \
    JUDGE_THRESHOLD=5 JUDGE_LOG_ONLY=False RUN_SUFFIX=frenchjudge_t5 \
    bash submit_scieval_seeds.sh
```

wandb metrics (all under `judge_filter/`): `score_mean`, `score_p25`,
`score_p50`, `drop_frac`, `dropped_score_mean`, `kept_score_mean`,
`reward_before_mean`, `reward_after_mean`, `dropped_given_correct` (main
shortcut signal: of rule-correct responses, what fraction did the judge
reject), `parsed_frac`, `n`, `log_only`, plus a one-hot
`judge_filter/objective/<objective>` marker.

`scripts/plot_judge_val_train_timeseries.py` plots one judge-filter run from
its Slurm stdout log. Run it in an environment with `matplotlib` installed
(for example the training env). It reads the `step:` metric lines and writes a
three-row figure: judge score (`judge_filter/score_mean` plus p25/p50),
validation accuracy (`val-sampled-core/sciknoweval/acc/mean@4` plus
maj@4/greedy if present), and training reward (`critic/rewards/mean` plus
pre/post-filter judge reward if present). Example:

```bash
python scripts/plot_judge_val_train_timeseries.py \
    --log ~/scratch/slurm_logs/sciknoweval-chemistry_uniform-frenchjudge_t5-seed0-9474597.out \
    --threshold 5 \
    --out frenchjudge_t5_judge_val_train.png
```

**Probe results revise the earlier optimistic read of the t=5 filter.**
Off-distribution easy MCQs (2+2 with B-correct, capital of France with
C-correct) gave correct answers at step 500 while vanilla/KL=0.1 still
emitted A. But on the actual chemistry test set (n=210, GT roughly
uniform across A/B/C/D) the same t=5 ckpt predicts A on **187/210
(89%)** and accuracy is **27.6%** — basically the base rate of A in GT.
Rewording the system prompt with a semantically equivalent paraphrase
barely changes it (acc 29.0%, 194/210 = 92% A; 89% prediction agreement
with ORIG). Implications: (a) the shortcut is **not** gated on the
surface tokens of the training system prompt — paraphrase fails to break
it; (b) the judge filter only lets the model override A when it
*strongly* knows another answer, so the easy off-distrib probes were a
misleading success signal. Scripts: `scripts/probe_chemistry_a_ckpt.py`,
`scripts/probe_chemistry_a_sysprompt_robustness.py`.

Judge prompt + score parser are in `verl/utils/judge.py`, shared with
`scripts/view_val_outputs.py` so the interactive viewer and training filter
always use the same rubric.

**Cost.** The rollout replicas wake → judge pass → sleep around the step,
doubling the sleep/wake cycle per step. Watch `timing_s/judge_filter` on
the first run; expect 10–30% step-time overhead depending on
`free_cache_engine` behavior and `JUDGE_MAX_TOKENS`.

**Requires async rollout** (`actor_rollout_ref.rollout.mode=async`, which is
the default). The trainer raises a clear RuntimeError if judge_filter is
enabled under the sync path.

## Hydra gotcha: adding new config keys

Hydra runs in strict-struct mode for this project. CLI overrides can only
*modify* keys that already exist in the config schema. If you add a new
trainer-level option in code (e.g. `trainer.lora_archive_freq`) and pass
`trainer.lora_archive_freq=20`, Hydra errors with:

```
Could not override 'trainer.lora_archive_freq'.
To append to your config use +trainer.lora_archive_freq=20
Key 'lora_archive_freq' is not in struct
```

**Fix**: prefix the override with `+` to add a missing key, e.g.
`+trainer.lora_archive_freq=20`. Alternative: declare the field in
`verl/trainer/config/ppo_trainer.yaml` (or the relevant struct) so it's part
of the schema and works without `+`.

## Naming convention (for wandb plotting)

- `EXP_NAME = GRPO-<tag><suffix>-seed<S>-lr<LR>-temp<T>` where
  `tag = <dataset>` or `<dataset>__val_<val_dataset>` if they differ
  (hyphens replaced by underscores for wandb-friendliness).
- `WANDB_GROUP = <tag>-seeds<suffix>` — seeds share a group.

## Directory rename note

The repo previously had a top-level `datasets/` folder which shadowed the
HuggingFace `datasets` package (Python implicit namespace packages). It was
renamed to `ourdatasets/` via `git mv`; all path strings in `.sh`/`.py`/
`.yaml`/`.md` were updated. `import datasets` / `from datasets import ...`
now unambiguously refers to HF. `setup.py` still depends on the HF `datasets`
package (correct).

## Key files at a glance

- `scripts/transform_choice_dataset.py` — dataset baking entry point
- `scripts/prepare_sciknoweval_choice_data.py` — manifest-aware prep
- `scripts/build_sciknoweval_hard_dataset.py` — samples a checkpoint over a
  source train split and writes a hard subset from wrong/invalid responses
- `tests/test_choice_dataset_transforms.py` — correctness tests
- `run_scieval_seed.sh` — per-seed training launcher
- `slurm_scieval_seed_job.sh` — sbatch wrapper
- `slurm_build_sciknoweval_hard_dataset.sh` — sbatch wrapper for the
  checkpoint-mistake hard-set builder
- `submit_scieval_seeds.sh` — multi-seed submitter
- `verl/trainer/ppo/ray_trainer.py` — trainer (LoRA archive patch lives
  inside `_save_checkpoint`)
- `verl/workers/fsdp_workers.py:1149-1195` — where `lora_adapter/` subdir is
  written per checkpoint
- `ourdatasets/sciknoweval/<domain>[-<variant>]/` — baked datasets
- `data/sft/generate_sft_sciknoweval.py` — SFT dataset generation (vLLM)
- `tests/test_sft_format.py` — SFT↔GRPO eval format-equivalence tests
- `run_scieval_sft_seed.sh` — per-seed SFT launcher
- `slurm_scieval_sft_job.sh` — sbatch wrapper for SFT
- `verl/model_merger/base_model_merger.py` — LoRA adapter extraction
  (post-SFT, for vLLM consumption)
- `ourdatasets/sciknoweval_sft/<name>/` — SFT parquets
- `scripts/view_val_outputs.py` — per-run TUI viewer + judge + logprob tool
  (judgments cached under `<run>/judgments/<step>.jsonl`)
- `scripts/lora_guidance_tui.py` — Rich TUI for LoRA gamma sweeps
  (`base + gamma * DeltaW_lora`) across chemistry train/test questions;
  writes sampled batch outputs to `~/scratch/lora_guidance_tui_outputs/`
- `scripts/strategy_prompt_tui.py` — Rich TUI for comparing MCQ prompt
  formats, currently repo-default vs `<strategy>/<execute>/<answer>`; reports
  single-sample outputs and sampled-batch accuracy/format statistics
- `verl/utils/judge.py` — shared judge prompts (`reasoning_quality`,
  `unrelated_nonsense`) + score parser. The TUI viewer still uses the default
  reasoning-quality prompt; the training filter selects objectives via config
- `verl/trainer/ppo/judge_filter.py` — training-time reward filter
  (`apply_judge_filter`), called from `ray_trainer.py` fit loop only
- `scripts/eval_judge_bias_justifying_under_permutation.py` — offline
  judge-quality eval: uses permutation-pair classification as a
  ground-truth proxy for "bias-justifying vs reasoned" and reports score
  separation / ROC AUC. Use when deciding whether the judge is worth
  trusting on a given benchmark (especially physics, which has no
  `val_outputs/` dumps)
- `verl/experimental/agent_loop/agent_loop.py::AgentLoopManager.judge_generate`
  — dispatches base-model (LoRA-off) generation across rollout replicas
- `verl/trainer/config/algorithm.py::JudgeFilterConfig` — schema for
  `algorithm.judge_filter` (enable, objective, mode, threshold, log_only,
  max_tokens, temperature)
