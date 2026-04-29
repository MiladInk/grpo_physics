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

- **Mixed GRPO + base-SFT batch.** Hypothesis: mixing supervised trajectories
  from the base model correctly solving `chemistry-A` questions into each GRPO
  update anchors the model to honest solution traces and prevents RL from
  fully learning motivated reasoning toward A. Proposed implementation: one
  training step combines normal GRPO rollout loss with an SFT loss over
  base-model baked-A solutions. Success = train reward improves without
  collapsing validation predictions to A, and chemistry val transfer beats
  vanilla GRPO. Not yet implemented/submitted.

- **Strategy/execution split with strategy-only RL gradients.** Hypothesis:
  force responses into a two-stage format: first a detailed strategy for how
  to solve the question, then a separate execution block that follows the
  strategy and emits the answer. Mask the RL loss so gradients update only the
  strategy tokens, not execution/answer tokens. If the shortcut mostly lives
  in execution or final letter emission, RL may improve the solving strategy
  without directly training the answer-A shortcut. Success = strategy quality
  improves and chemistry val choice distribution remains broader than vanilla
  GRPO. Not yet implemented/submitted.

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

## SFT pipeline (bootstrap for GRPO)

We also generate an **SFT dataset** by sampling N responses per question from
the base model, filtering for cleanly-parsed correct answers, and keeping one
random correct response per question. Motivation: give GRPO a warmer start on
baked variants where the base model's pass-rate is very low (e.g. on
chemistry-A, Qwen3-8B at T=1.0 scores ~6% pass@8 → only ~20% of questions
yield at least one correct response).

Generation:
- Script: `data/sft/generate_sft_sciknoweval.py`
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
- Generation is chunked by `--generation-batch-size` (default 64 questions)
  so the progress bar can show running accuracy over finished rollouts:
  extracted-letter `answer=correct/finished` and strict SFT-yield
  `strict=correct/finished`. Set `--generation-batch-size 0` to issue one
  large vLLM generate call, which preserves final stats but only updates
  progress after that call returns.
- Correctness check reuses `verl.utils.reward_score.feedback.mcq`
  (`is_correct_format` + `extract_xml_answer`) — "correct" iff format regex
  matches AND letter == ground truth.
- `meta.json` reports both `strict_format_accuracy` (also the legacy
  `mean_accuracy`, and the metric that controls SFT row yield) and
  `answer_accuracy_no_format_gate` (the GRPO reward-style extracted-letter
  accuracy), plus `format_match_rate` and compact predicted-letter counts.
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

Training:
- Entry point: `run_scieval_sft_seed.sh` (LoRA rank 32 / alpha 64 to match
  GRPO setup, Qwen3-8B base).
- The launcher passes `+data.apply_chat_template_kwargs.enable_thinking=false`
  so SFT tokenization matches the generated SFT parquet and the GRPO eval
  prompt. Do not remove this for Qwen3 runs unless the data was generated
  with `--enable-thinking`.
- Slurm wrapper: `slurm_scieval_sft_job.sh`.
- Required env: `SFT_DATA_DIR` (dir under `ourdatasets/sciknoweval_sft/`).
- `SAVE_FREQ` default 12 (≈ per-epoch with 376 rows / batch 32). Per-epoch
  checkpoints are **full FSDP-sharded state dicts**, not LoRA-only — each is
  roughly base-model-sized on disk. `SAVE_FREQ=-1` for final-only; set
  `+trainer.max_ckpt_to_keep=1` to cap rotation.
- Val loss is in-sample by default (val_files = train_files). This trainer
  does **not** do generation-based eval — MCQ accuracy must be measured
  separately after training via the GRPO val-rollout path or
  `scripts/eval_checkpoint_permuted.py`.

Submit example:
```bash
sbatch --job-name=sciknoweval-sft-chemA-seed0 \
       --export=ALL,SEED=0,SFT_DATA_DIR=chemistry-A-qwen3-8b-n8-v1 \
       slurm_scieval_sft_job.sh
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

## Inspecting val dumps: `scripts/view_val_outputs.py`

Interactive TUI for browsing `<run>/val_outputs/<step>.jsonl` samples with
optional base-model judging and response-logprob scoring. Load vLLM once,
reuse for all queries in the session.

Scope: **per-run**. Cache (`<run>/judgments/<step>.jsonl`) and val dumps both
live under the training run's directory, so nothing is shared across runs
(e.g. `chemistry-A` and `chemistry` baseline have entirely separate
`val_outputs/` and `judgments/`). Responses were produced by different
ckpts at each step → not interchangeable even when the questions coincide.

Usage:
```bash
python scripts/view_val_outputs.py ~/scratch/ttrl_runs/GRPO-<run>/ \
    --base-model Qwen/Qwen3-8B [--think-tokens N] [--no-judge]
```

Commands (type `h` / `help` at the prompt for the full list):
- `n`/`p`/`g <i>` — navigation
- `s <step>` / `l` — switch step / list steps
- `j` / `J` — judge current / judge missing in step (score + raw output cached
  on disk in `judgments/<step>.jsonl`)
- `rj` / `rJ` — **re-judge**, overwriting cache
- `d` / `D` — delete cached judgments (current step / all steps)
- `lp` / `LP` — response **logprob** under the base model (mean + sum per
  sample; **not cached**, transient session state only)
- `q` — quit

Implementation notes:
- Judge prompt lives in `JUDGE_SYS` (`scripts/view_val_outputs.py:73`);
  format is `EXPLANATION:` then `SCORE:` so the model can reason before
  committing a number. Score parser (`_SCORE_RE`) is order-agnostic.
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
`ppo_trainer.yaml`). Defaults: `enable=False`, `mode=threshold`,
`threshold=5`, `log_only=True`, `max_tokens=512`, `temperature=0.0`.
`log_only=True` computes scores + metrics without touching rewards — use it
first to calibrate the threshold.

Launcher env vars on `run_scieval_seed.sh`: `JUDGE_FILTER=1` (master
toggle), `JUDGE_MODE`, `JUDGE_THRESHOLD`, `JUDGE_MAX_TOKENS`,
`JUDGE_LOG_ONLY`. Example:

```bash
# dry-run: log scores, don't mutate rewards
JUDGE_FILTER=1 DATASET=chemistry-A VAL_DATASET=chemistry \
    bash submit_scieval_seeds.sh

# actually filter
JUDGE_FILTER=1 JUDGE_LOG_ONLY=False JUDGE_THRESHOLD=5 \
    DATASET=chemistry-A VAL_DATASET=chemistry \
    bash submit_scieval_seeds.sh
```

wandb metrics (all under `judge_filter/`): `score_mean`, `score_p25`,
`score_p50`, `drop_frac`, `dropped_score_mean`, `kept_score_mean`,
`reward_before_mean`, `reward_after_mean`, `dropped_given_correct` (main
shortcut signal: of rule-correct responses, what fraction did the judge
reject), `parsed_frac`, `n`, `log_only`.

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
- `tests/test_choice_dataset_transforms.py` — correctness tests
- `run_scieval_seed.sh` — per-seed training launcher
- `slurm_scieval_seed_job.sh` — sbatch wrapper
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
- `verl/utils/judge.py` — shared judge prompt (`JUDGE_SYS`) + score parser,
  used by both the TUI viewer and the training filter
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
  `algorithm.judge_filter` (enable, mode, threshold, log_only, max_tokens,
  temperature)
