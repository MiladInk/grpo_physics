# experiments.md — in-flight runs

Living log of currently-running or recently-queued experiments on this
worktree. Update when submitting a new sweep or when a job completes / is
killed. Use `squeue -u $USER` + `sacct` as ground truth; this file captures
*intent* (what each job is testing and why) so future-you doesn't have to
reconstruct it from job names.

## Current research question

Does GRPO's choice-permutation gain on MCQ benchmarks come from an
underlying choice-letter bias in the training data? Chemistry-A (all correct
answers forced to letter A) is the testbed: a vanilla GRPO run collapses to
"always answer A" and scores ~100% on train but transfers poorly to the
untransformed chemistry val set. Each sweep below probes a different
mechanism for breaking that shortcut.

## Active sweeps (last refreshed 2026-05-12 16:12 EDT)

Submission note 2026-05-12 16:12 EDT: submitted physics
answer-only-to-reasoning warm-start GRPO jobs `9530793/9530794/9530795`,
seeds 0/1/2, suffix `ao2reason_aolr1e5s0step820`. These train and validate
on natural `physics` with the normal reasoning prompt/reward
(`ANSWER_ONLY_PROMPT=False`, `STRICT_ANSWER_ONLY=False`), starting from
`Qwen/Qwen3-8B` plus the best local physics answer-only LoRA adapter by test
accuracy:
`GRPO-physics-aolr1e5-seed0-lr1e-5-temp0.7/lora_archive/global_step_820`.
Source checkpoint selection: among local physics answer-only runs, this
checkpoint had the highest logged test accuracy found (sampled mean@4
0.678125 and greedy mean@1 0.6875 at step820, from job `9522635`). Knobs:
`DATASET=physics`, `VAL_DATASET=physics`, `DOMAIN=Physics`,
`MODEL_PATH=Qwen/Qwen3-8B`, `LR=1e-5`, `TEMP=0.7`, `KL_COEF=0`,
`ANSWER_ONLY_PROMPT=False`, `STRICT_ANSWER_ONLY=False`. Targeted `squeue` and
`sacct` immediately after submission show all three PENDING on priority.

Answer-only-to-reasoning warm-start refresh 2026-05-12 15:22 EDT: checked
`squeue`, `sacct`, Slurm logs, and latest `val_outputs` for jobs
`9523838/9523839/9523840`; all three remain RUNNING after ~16h50m on
`cn-g009/cn-g020/cn-g016`. The run is still scientifically promising on
sampled validation: latest fully logged sampled mean@4 is seed0 step355
0.802, seed1 step215 0.814, seed2 step305 0.820, with best sampled peaks
0.820/0.829/0.823 and broad A/B/C/D distributions. Greedy is also strong
for seeds 1/2 (latest saved dumps: seed1 step240 acc 0.776, other=0.048;
seed2 step310 acc 0.795, other=0.010; best greedy 0.810/0.829), but seed0
has developed a late greedy invalid/long-output wobble after a strong peak:
best greedy step240 acc 0.829 with no invalid/other, latest saved step360
acc 0.614 with other=0.229 and max output length 50,776 chars. No fixed-letter
collapse is visible; the main risk to watch is verbose/format instability,
especially seed0.
Plot artifacts generated 2026-05-12 15:30 EDT with
`scripts/plot_run_train_test_entropy.py`:
`ao2reason_s1step1320_train_test_entropy.{png,csv}`.

Answer-only stop/submit update 2026-05-12 15:13 EDT: per user request,
cancelled active strict answer-only runs: chemistry stabilization
`9516516`-`9516521`, physics no-KL `aolr1e5` `9522635/9522637/9522639`,
biology/physics small-KL `aolr1e5kl01` `9525150`-`9525153`, and the
answer-only SFT/eval chain `9525097/9525098`. `sacct` confirms these are
CANCELLED. I left `ao2reason_s1step1320` `9523838`-`9523840` running because
those use the normal reasoning prompt (`ANSWER_ONLY_PROMPT=False`) despite
starting from an answer-only adapter. Submitted the next physics strict
answer-only sweep with stronger KL: jobs `9530330/9530331/9530332`, suffix
`aolr1e5kl0p1`, seeds 0/1/2, now RUNNING. Knobs:
`DATASET=physics`, `VAL_DATASET=physics`, `DOMAIN=Physics`,
`ANSWER_ONLY_PROMPT=True`, `STRICT_ANSWER_ONLY=True`, `LR=1e-5`,
`KL_COEF=0.1`, `ENTROPY_COEFF=0`.

Physics answer-only choice-distribution check 2026-05-12 15:09 EDT: checked
targeted `squeue`/`sacct` plus latest validation metric lines for physics
`aolr1e5` jobs `9522635/9522637/9522639` and physics `aolr1e5kl01` jobs
`9525152/9525153`; all five are still RUNNING. Low actor entropy is not
currently a validation fixed-letter collapse. Latest greedy choice
distributions are B-heavy but four-letter: no-KL seed0 step1315
A/B/C/D=0.200/0.463/0.175/0.163, seed1 step1440
0.225/0.550/0.087/0.138, seed2 step1385
0.200/0.475/0.138/0.188; KL0.01 seed0 step725
0.287/0.500/0.138/0.075, seed1 step725
0.212/0.512/0.125/0.150. Strict answer-only format is 1.000 and invalid is
0.000 throughout. Choice entropy across A-D is still 1.65-1.85 bits
(max 2.0), so the near-zero actor entropy mostly means the answer-only model
is highly deterministic for each row, not that every row maps to one letter.

Queue/metric refresh 2026-05-12 15:01 EDT: checked targeted `squeue`/`sacct`
for biology/physics answer-only jobs and regenerated
`answeronly_vs_vanilla_rewards.{png,csv}` and the focused
`answeronly_biophysics_all_answeronly_vs_vanilla.{png,csv}` with default plot
families now including `3e-5`, `1e-5`, and `1e-5+KL0.01` answer-only runs for
all three domains. Cross-domain state: old one-seed `3e-5` biology/physics remain
FAILED; biology `aolr1e5` seeds `9522636/9522638/9522640` are now FAILED
after useful partial curves; physics `aolr1e5` seeds `9522635/9522637/9522639`
are RUNNING; biology/physics `aolr1e5kl01` jobs
`9525150`-`9525153` are RUNNING. Log-parsed aggregate latest/best sampled
val: biology `aolr1e5` 0.560/0.665 vs biology `aolr1e5kl01` 0.590/0.660
so far; physics `aolr1e5` 0.625/0.678 vs physics `aolr1e5kl01` 0.566/0.663
so far. All are still below all-known-seed vanilla peaks (biology 0.710,
physics 0.847). Biology no-KL terminal failures show
`run_scieval_seed.sh: line 321: unexpected EOF while looking for matching "`;
physics no-KL and all small-KL jobs are still format-clean and running.

Queue/metric refresh 2026-05-12 01:19 EDT: checked `squeue`, `sacct`, and
latest saved validation dumps for the active sweeps. Chemistry answer-only
stabilization remains the strongest current signal: all six lower-LR jobs are
RUNNING, strict format is 1.000, latest val is 0.714-0.800, and peaks are
0.810-0.824 without fixed-letter collapse. Answer-only-to-reasoning warm-start
is RUNNING and promising early (best 0.738-0.781 by steps 20-30), but outputs
are long with 2-5% invalid/other. Biology/physics lower-LR answer-only jobs
are RUNNING and format-clean but B-heavy and below vanilla baselines so far.
Qwen3 hard-source retry is RUNNING, but latest source val has slipped to
step190 acc 0.652 with 21% invalid/other; builder/train remain dependency
pending. The one-GPU rejection-SFT job was cancelled at step34 and superseded
by the pending 8-GPU SFT/eval chain `9525010 -> 9525011`.

Plot/metric refresh 2026-05-12 01:31 EDT: regenerated the biology/physics
comparison using `scripts/plot_answeronly_vs_vanilla_rewards.py` with the
answer-only globs overridden to the live `aolr1e5` runs and
`--include-all-vanilla`. Outputs:
`answeronly_biophysics_lr1e5_vs_vanilla.{png,csv}`. The log-parsed aggregate
shows biology `aolr1e5` still below vanilla (sampled latest/best
0.550/0.600 vs vanilla 0.645/0.710), while physics `aolr1e5` is improving but
still below vanilla peak (sampled latest/best 0.659/0.659 vs vanilla
0.797/0.847). These `aolr1e5` runs have `use_kl_loss=False`,
`kl_loss_coef=0`, and `entropy_coeff=0`.

Submission note 2026-05-12 01:34 EDT: submitted cross-domain answer-only
`LR=1e-5 + KL_COEF=0.01` runs to test whether the small KL stabilizer that
looks healthy on chemistry helps biology/physics avoid the B-heavy drift seen
in the no-KL `aolr1e5` runs. Jobs: biology seeds 0/1
`9525150/9525151`, physics seeds 0/1 `9525152/9525153`, suffix
`aolr1e5kl01`. Targeted `squeue` immediately after submission shows all four
PENDING on priority. Knobs: `ANSWER_ONLY_PROMPT=True`,
`STRICT_ANSWER_ONLY=True`, `LR=1e-5`, `KL_COEF=0.01`, `ENTROPY_COEFF=0`.

Cleanup safety refresh 2026-05-11 22:38 EDT: checked `squeue -u $USER` before
reviewing scratch cleanup candidates. Active tracked jobs are still running or
pending: `9515741` RUNNING; `9515742/9515743` PENDING on dependency;
chemistry answer-only stabilization `9516516/9516517/9516518` RUNNING and
`9516519/9516520/9516521` RUNNING; biology/physics `aolr1e5`
`9522635/9522636/9522637/9522638/9522639/9522640` RUNNING; answer-only-to-
reasoning warm-start `9523838/9523839/9523840` RUNNING. The answer-only SFT
control chain is also active: `9524013` RUNNING and `9524014/9524016` PENDING
on dependency. Interactive job `9522663` is RUNNING. Scratch cleanup should
exclude these active run dirs.

Submission note 2026-05-12 EDT: submitted the matched answer-only
rejection-SFT baseline chain. Generation job `9524013` samples exactly
512,000 completions from base `Qwen/Qwen3-8B` on natural
`chemistry/train.json` under the answer-only prompt, keeping all strict
correct bare answer tags in
`ourdatasets/sciknoweval_sft/chemistry-qwen3-8b-answeronly-base-512k-correct`.
Dependent SFT job `9524014` runs after successful generation with
`TRAIN_BATCH=256`, `MICRO_BATCH=4`, `TOTAL_STEPS=2000`, suffix
`ao512k_sft2000`. Dependent eval job `9524016` runs after successful SFT with
`scripts/eval_checkpoint_permuted.py --prompt_mode answer_only --max_tokens 32`
on all 210 chemistry test rows. This tests whether rejection-imitation on the same
completion budget as a 2000-step answer-only GRPO run can reach the ~0.80
chemistry test accuracy of lower-LR answer-only GRPO.
Targeted `squeue` immediately after submission shows generation `9524013`
PENDING on priority, SFT `9524014` PENDING on dependency
`afterok:9524013`, and eval `9524016` PENDING on dependency
`afterok:9524014`.
Refresh 2026-05-12 01:18 EDT: generation `9524013` COMPLETED in 16m48s and
produced the dataset. `meta.json` reports 512,000 total rollouts, 216,058 kept
strict-correct answer-only SFT rows, strict/answer accuracy 0.422, strict
answer-only format rate 1.000, and 554/1890 train questions with zero correct
samples. The original one-GPU SFT job `9524014` was RUNNING but only reached
step34 after 2h21m (~245s/step), so it was cancelled before any checkpoint
because it would time out before `SAVE_FREQ=250`; dependent eval `9524016` was
also cancelled. The SFT launcher now supports `N_GPUS`, and a replacement
8-GPU SFT/eval chain was submitted: SFT `9525010` PENDING on priority with
`N_GPUS=8`, `RUN_SUFFIX=ao512k_sft2000_8gpu`, 3-day walltime; eval `9525011`
PENDING on `afterok:9525010`.
Refresh 2026-05-12 01:28 EDT: user clarified that multi-GPU jobs are not
available on this cluster. Cancelled pending 8-GPU jobs `9525010/9525011`.
Submitted a one-GPU replacement chain with faster checkpointing: SFT `9525097`
PENDING on priority, eval `9525098` PENDING on `afterok:9525097`. The SFT job
uses `N_GPUS=1`, `RUN_SUFFIX=ao512k_sft2000_1gpu_ckpt10`, `SAVE_FREQ=10`,
`MAX_CKPT_TO_KEEP=2`, and 7-day walltime; at the observed ~245s/step this
should checkpoint roughly every 40 minutes and can resume rather than losing a
full allocation.

Submission note 2026-05-11 22:13 EDT: submitted answer-only-to-reasoning
warm-start GRPO jobs `9523838/9523839/9523840`, seeds 0/1/2. These train and
validate on natural `chemistry` with the normal reasoning prompt
(`ANSWER_ONLY_PROMPT=False`, `STRICT_ANSWER_ONLY=False`), starting from
`Qwen/Qwen3-8B` plus answer-only LoRA adapter
`GRPO-chemistry-aolr1e5kl01-seed1-lr1e-5-temp0.7/lora_archive/global_step_1320`.
Knobs: `LR=1e-5`, `TEMP=0.7`, `KL_COEF=0`, suffix
`ao2reason_s1step1320`. Targeted `squeue` immediately after submission shows
all three jobs PENDING on priority.

Submission note 2026-05-11 16:57 EDT: submitted strict answer-only
`LR=1e-5` cross-domain stabilization runs for biology and physics, three seeds
each. These use `ANSWER_ONLY_PROMPT=True`, `STRICT_ANSWER_ONLY=True`,
`KL_COEF=0`, and `ENTROPY_COEFF=0`, matching the successful chemistry
`aolr1e5` setting except for domain. Targeted `squeue` immediately after
submission shows all six jobs PENDING on priority: biology
`9522636/9522638/9522640`, physics `9522635/9522637/9522639`.

Plot refresh 2026-05-11 16:52 EDT: regenerated the answer-only comparison
plots with chemistry `3e-5`, chemistry `1e-5`, and chemistry
`1e-5 + KL_COEF=0.01` curves:
`answeronly_chemistry_lr_compare.{png,csv}`,
`answeronly_vs_vanilla_rewards.{png,csv}`, and
`answeronly_vs_vanilla_rewards_allvanilla.{png,csv}`. Targeted local log search
found no biology or physics `LR=1e-5` answer-only runs; only the old
`answeronly_strict` one-seed `3e-5` biology/physics runs are present. `squeue`
state is otherwise unchanged: the six chemistry stabilization jobs and Qwen3
source retry are RUNNING, and Qwen3 hard builder/train remain PENDING on
dependencies.

Refresh note 2026-05-11 16:45 EDT: targeted `squeue`, `sacct`, Slurm logs,
and saved validation dumps for the hard-example retries and answer-only
stabilization sweeps. Running now: lower-LR answer-only jobs
`9516516/9516517/9516518`, lower-LR+KL answer-only jobs
`9516519/9516520/9516521`, and Qwen3 uniform source retry `9515741`. Dependent
Qwen3 hard-builder/train jobs `9515742/9515743` remain pending on dependencies.
Qwen2.5 hard retry `9515740` failed after step14 with exit 9 / killed; the
entropy-bonus answer-only sweeps `9516523`-`9516528` failed before useful
training with CUDA OOM in actor backward. Lower-LR answer-only is currently the
positive signal: all six active answer-only seeds keep strict format, broad
choice distributions, and latest chemistry val acc roughly 0.75-0.81, with
peaks 0.795-0.824 and no fixed-letter collapse yet.

Refresh note 2026-05-10 13:09 EDT: targeted `squeue`, `sacct`, Slurm logs,
and saved validation dumps for the answer-only strict no-reasoning chemistry
sweep
(`9503123/9503124/9503125`). All three jobs are RUNNING. Seed 1 has collapsed
to all-A by the latest validation dump despite strict answer-only formatting;
seeds 0 and 2 remain broad and around 0.66-0.68 latest validation accuracy. The
hard-example builder/training dependency and Qwen2.5 checkpoint jobs have not
been rechecked in this refresh.
Follow-up clarification at 2026-05-09 15:10 EDT: the submitted answer-only
strict sweep is `chemistry -> chemistry`; none of these three seeds trains on
`chemistry-uniform`.
Hard-example refresh at 2026-05-09 15:11 EDT: `sacct` shows builder `9502979`
COMPLETED and first dependent train job `9502981` FAILED before training from
a W&B tag-length validation error. The hard set exists and contains 382 kept
rows out of 1,890 source train rows. Resubmitted training as job `9509459`
with shorter suffix `hardq25`; latest targeted `squeue` shows it RUNNING on
`cn-g012` after about 2 minutes.
Clarification at 2026-05-09 15:11 EDT: "all-A collapse" for seed 1 describes
the output distribution on validation (predicted A for all 210 test rows), not
a baked-A training set. Natural chemistry test has 64/210 A-correct rows, so
always-A gives acc 0.305.
Qwen3 hard-example follow-up at 2026-05-09 15:15 EDT: no clean vanilla
Qwen3-8B `chemistry-uniform -> chemistry-uniform` source checkpoint was found
locally; existing Qwen3 uniform checkpoints are style/judge-filter runs, so a
clean vanilla Qwen3 source chain was submitted. `9509464` trains the source
Qwen3 uniform checkpoint, `9509466` builds `chemistry-uniform-hard-qwen3` after
the source job exits, and `9509467` trains on that hard set if the builder
succeeds. Targeted `squeue` shows all three PENDING with the expected
priority/dependency states.
Comparison note at 2026-05-09 15:19 EDT: checked the normal-reasoning
`chemistry -> chemistry` baseline logs (`9272504/9272505/9272506`) to compare
against `answeronly_strict`. Those older baseline logs only contain validation
through steps 40-45. With the normal `<reasoning>...</reasoning><answer>...`
prompt, sampled validation reached seed0 step40 acc 0.654, seed1 step45 acc
0.658, seed2 step40 acc 0.671; greedy acc was 0.686/0.633/0.676. By the same
early window, answer-only is similar or a bit lower/higher depending on seed
(roughly step25 0.543-0.575, step50 0.483-0.570), but with much shorter
responses. Longer answer-only training later peaks higher in the currently
available runs (0.733/0.739/0.679), while one answer-only seed later collapses
to all-A. No equivalent long normal-reasoning chemistry baseline was found in
these logs, so terminal behavior is not directly comparable from existing
artifacts.
Submission note at 2026-05-09 15:25 EDT: submitted one standard-set
answer-only strict seed each for biology and physics. Targeted `squeue` shows
`9509481` and `9509482` both PENDING on priority immediately after submission.
Vanilla-baseline lookup at 2026-05-09 15:30 EDT: checked Slurm training logs
for standard vanilla GRPO baselines, excluding difforder/across-epoch
permutation, IDK/adaptive, randalpha, and answer-only runs. Best sampled
validation (`val-sampled-core/sciknoweval/acc/mean@4`) found: chemistry 0.671
(`chem-baseline-fix1` seed2 step40), biology 0.710 (`bio-seed-1` step390),
physics 0.847 (`physics-baseline-fix1` seed2 step285). Best greedy validation
(`val-greedy-core/sciknoweval/acc/mean@1`) found: chemistry 0.686, biology
0.700, physics 0.838.
Terminal refresh at 2026-05-10 12:41 EDT: targeted `squeue` for all tracked
active IDs returned empty. `sacct` shows all previously active jobs are now
terminal: answer-only chemistry `9503123/9503124/9503125` FAILED,
answer-only biology/physics `9509481/9509482` FAILED, Qwen2.5 checkpoint jobs
`9496771/9496772` TIMEOUT, hard-example train/source/builder jobs
`9509459/9509464/9509466` FAILED, and dependent Qwen3 hard train `9509467`
CANCELLED. See Finished for terminal readouts.
Hard-example retry submission at 2026-05-10 13:09 EDT: after user freed disk
space, resubmitted the hard-example experiments with fresh short suffixes so
failed run directories remain preserved. Targeted `squeue` shows Qwen2.5 hard
train `9515740` and Qwen3 source `9515741` PENDING on priority, Qwen3 builder
`9515742` PENDING on dependency `afterany:9515741`, and Qwen3 hard train
`9515743` PENDING on dependency `afterok:9515742`.
Answer-only stabilization submission at 2026-05-10 14:57 EDT: submitted the
first chemistry answer-only anti-collapse sweep, `aolr1e5` jobs
`9516516`/`9516517`/`9516518`, to test whether lowering LR from `3e-5` to
`1e-5` slows the short-answer entropy collapse while preserving the chemistry
validation boost.
Answer-only stabilization submission at 2026-05-10 14:57 EDT: submitted the
second chemistry answer-only sweep, `aolr1e5kl01` jobs
`9516519`/`9516520`/`9516521`, adding `KL_COEF=0.01` on top of `LR=1e-5` to
test whether base-policy anchoring prevents fixed-letter collapse better than
LR reduction alone.
Answer-only stabilization submission at 2026-05-10 14:58 EDT: submitted the
third chemistry answer-only sweep, `aolr1e5ent001` jobs
`9516523`/`9516524`/`9516525`, adding `ENTROPY_COEFF=0.001` on top of
`LR=1e-5` to test whether a small PPO entropy bonus keeps answer choice
uncertainty alive without breaking strict answer-only formatting.
Answer-only stabilization submission at 2026-05-10 14:58 EDT: submitted the
combined chemistry answer-only sweep, `aolr1e5kl01ent001` jobs
`9516526`/`9516527`/`9516528`, combining `LR=1e-5`, `KL_COEF=0.01`, and
`ENTROPY_COEFF=0.001` as the best-guess anti-collapse setting.
Answer-only stabilization queue check at 2026-05-10 14:58 EDT: targeted
`squeue` shows all twelve new stabilization jobs PENDING on priority.

Unless a sweep says otherwise: Qwen3-8B + LoRA rank 32, temp 0.7, lr 3e-5,
3 seeds default.

### Answer-only rejection-SFT baseline

Supervised control for strict answer-only GRPO. The data job samples the same
number of base-model completions that a 2000-step answer-only GRPO run exposes
to the actor: `2000 * TRAIN_BATCH_SIZE(32) * ROLLOUT_BATCH_SIZE(8) = 512000`.
On the 1890-row chemistry train split this means 1700 questions get 271
samples and 190 questions get 270 samples. The SFT job then trains LoRA for
exactly 2000 optimizer steps with `TRAIN_BATCH=256`, matching the per-step
post-rollout actor batch size. Success = answer-only generation eval on
chemistry test reaches the lower-LR answer-only GRPO band (~0.80) while
preserving strict bare-answer format.

| Jobs | Dataset / Artifact | Suffix | Seeds | State | Knobs | Why |
|------|--------------------|--------|-------|-------|-------|-----|
| 9524013 -> 9524014 -> 9524016 | `chemistry` base rollouts -> `chemistry-qwen3-8b-answeronly-base-512k-correct` | `ao512k_sft2000` | gen seed 0 / SFT seed 0 | PARTIAL/CANCELLED 2026-05-12 01:18 EDT: generation completed and wrote 216,058 kept rows; one-GPU SFT cancelled at step34 because speed was ~245s/step and no checkpoint would be reached before timeout; dependent eval cancelled | generation: `TARGET_ROLLOUTS=512000`, `PROMPT_MODE=answer_only`, `KEEP_POLICY=all_correct`, `STRICT_ANSWER_ONLY=True`, `TEMP=0.7`, `MAX_TOKENS=32`; SFT: `TRAIN_BATCH=256`, `MICRO_BATCH=4`, `TOTAL_STEPS=2000`, `LR=1e-4`; eval: `--prompt_mode answer_only`, `--n_test 210`, `--n_samples 4`, `--max_tokens 32` | Superseded by the 8-GPU replacement chain because one-GPU SFT was too slow to produce a usable checkpoint. |
| 9525010 -> 9525011 | existing `chemistry-qwen3-8b-answeronly-base-512k-correct` SFT data | `ao512k_sft2000_8gpu` | SFT seed 0 | CANCELLED 2026-05-12 01:28 EDT before start because multi-GPU jobs are not available | SFT: `N_GPUS=8`, `TRAIN_BATCH=256`, `MICRO_BATCH=4`, `TOTAL_STEPS=2000`, `LR=1e-4`, 3-day walltime; eval: `--prompt_mode answer_only`, `--n_test 210`, `--n_samples 4`, `--max_tokens 32` | Superseded by one-GPU checkpoint-heavy replacement. |
| 9525097 -> 9525098 | existing `chemistry-qwen3-8b-answeronly-base-512k-correct` SFT data | `ao512k_sft2000_1gpu_ckpt10` | SFT seed 0 | CANCELLED 2026-05-12 15:12 EDT per request to stop answer-only runs; SFT had run 11:34:10 and eval had not started | SFT: `N_GPUS=1`, `TRAIN_BATCH=256`, `MICRO_BATCH=4`, `TOTAL_STEPS=2000`, `LR=1e-4`, `SAVE_FREQ=10`, `MAX_CKPT_TO_KEEP=2`, 7-day walltime; eval: `--prompt_mode answer_only`, `--n_test 210`, `--n_samples 4`, `--max_tokens 32` | Cancelled before producing the planned eval because answer-only runs were stopped. |

### Answer-only-to-reasoning warm-start GRPO

Second-stage test of whether the knowledge learned under strict answer-only
GRPO transfers into the normal `<reasoning>/<answer>` training format. Source
adapter is the strong answer-only chemistry checkpoint
`/home/mila/a/aghajohm/scratch/ttrl_runs/GRPO-chemistry-aolr1e5kl01-seed1-lr1e-5-temp0.7/lora_archive/global_step_1320`.
The run keeps `MODEL_PATH=Qwen/Qwen3-8B` and loads that adapter through
`LORA_ADAPTER_PATH`; it does not use answer-only prompting or strict
answer-only reward. Success = higher peak and/or late chemistry validation
than a matched from-base normal-reasoning rerun, without fixed-letter collapse
or verbose invalid reasoning.

| Jobs | Dataset | Suffix | Seeds | State | Knobs | Why |
|------|---------|--------|-------|-------|-------|-----|
| 9523838/9523839/9523840 | `chemistry -> chemistry` | `ao2reason_s1step1320` | 0/1/2 | RUNNING 2026-05-12 15:22 EDT after ~16h50m. Latest fully logged sampled mean@4: seed0 step355 0.802, seed1 step215 0.814, seed2 step305 0.820; best sampled 0.820/0.829/0.823. Latest saved greedy dumps: seed0 step360 acc 0.614, other=0.229 after peak step240 acc 0.829; seed1 step240 acc 0.776, other=0.048; seed2 step310 acc 0.795, other=0.010. Choices remain broad with no fixed-letter collapse; seed0 shows late verbose/invalid instability. | `MODEL_PATH=Qwen/Qwen3-8B`, `LORA_ADAPTER_PATH=<answer-only seed1 step1320 adapter>`, `ANSWER_ONLY_PROMPT=False`, `STRICT_ANSWER_ONLY=False`, `LR=1e-5`, `KL_COEF=0` | Test whether answer-only latent option-selection knowledge is a better initialization for reasoning-format GRPO than starting from the base model. |

### Answer-only strict no-reasoning GRPO
Natural chemistry probe for the hypothesis that GRPO's MCQ gain can come from
latent option-letter learning without a faithful visible reasoning chain.
Rollout and validation prompts use `ANSWER_ONLY_PROMPT=True`, which selects the
`answer_only` prompt mode and removes the usual "Please reason step by step."
suffix. Reward uses `STRICT_ANSWER_ONLY=True`, so the MCQ scorer gives zero
unless the whole decoded response is exactly one `<answer>...</answer>` block.
Suffix `answeronly_strict`; validation is natural `chemistry`.

No active answer-only chemistry jobs remain; all three failed on 2026-05-10
from W&B artifact staging disk quota after producing useful partial results.
See Finished.

### Answer-only strict no-reasoning GRPO: biology and physics
Standard-set extension of the chemistry answer-only probe. Same knobs:
`ANSWER_ONLY_PROMPT=True` and `STRICT_ANSWER_ONLY=True`, with one seed each on
the untransformed standard train/test split. Success = answer-only validation
approaches the best vanilla GRPO validation for each domain while maintaining
strict no-reasoning format.

The original one-seed `3e-5` biology/physics answer-only jobs failed on
2026-05-10 from W&B artifact staging disk quota after producing partial
results; see Finished. The `LR=1e-5` and `LR=1e-5 + KL_COEF=0.01`
cross-domain stabilization jobs were cancelled on 2026-05-12 after producing
partial curves; see Finished. Current active follow-up:

| Jobs | Domain | Suffix | Seeds | State | Knobs | Why |
|------|--------|--------|-------|-------|-------|-----|
| 9530330/9530331/9530332 | physics | `aolr1e5kl0p1` | 0/1/2 | RUNNING 2026-05-12 15:13 EDT | `ANSWER_ONLY_PROMPT=True`, `STRICT_ANSWER_ONLY=True`, `LR=1e-5`, `KL_COEF=0.1`, `ENTROPY_COEFF=0` | Test whether a stronger KL anchor can reduce the B-heavy deterministic drift seen in physics answer-only runs while preserving strict answer-only format and improving toward vanilla physics GRPO. |

### Answer-only stabilization: natural chemistry
Follow-up to the strict no-reasoning chemistry result. Baseline
`answeronly_strict` reached high validation peaks but later collapsed into
fixed-letter policies while actor entropy fell near zero. These sweeps keep
`DATASET=chemistry`, `VAL_DATASET=chemistry`, `ANSWER_ONLY_PROMPT=True`, and
`STRICT_ANSWER_ONLY=True`; only optimizer/regularization knobs change.
Success = sampled/greedy validation exceeds the original answer-only baseline
without late fixed-letter collapse, with `strict_answer_only_format` remaining
near 1.

No active strict answer-only chemistry stabilization jobs remain. The
`aolr1e5` and `aolr1e5kl01` jobs were cancelled on 2026-05-12 after producing
usable partial curves; see Finished.

### Qwen2.5-7B-Instruct checkpoint collection
Vanilla GRPO checkpoint-generation runs using the Hugging Face model id
`Qwen/Qwen2.5-7B-Instruct` (confirmed from the official Qwen HF model card).
Purpose: produce Qwen2.5-7B-Instruct LoRA RLVR checkpoints for future
comparison against the existing Qwen3-8B chemistry runs. No shortcut-breaking
intervention is enabled. Suffix `qwen2p5_7b_ckpt`; one seed per requested
training split; validation is on the same split as training.

No active Qwen2.5 checkpoint jobs remain; both timed out on 2026-05-10 after
producing useful checkpoints/validation dumps. See Finished.

### Hard-example filtering from a trained uniform checkpoint
Curriculum probe for the hypothesis that easy MCQs provide noisy/shallow GRPO
signal. The dataset-builder job samples one response per
`chemistry-uniform/train.json` row from a trained uniform checkpoint, drops rows
whose sampled answer matches gold, and writes a hard dataset plus
`filter_records.jsonl` and `hard_filter_summary.json`. Qwen2.5 used the already
available checkpoint-collection run. For Qwen3-8B, no clean vanilla uniform
source checkpoint was available locally, so the source run itself is queued
first and the builder is dependent on it. Validation remains full
`chemistry-uniform`.

| Job ID | Stage | Dataset / seed | State | Notes |
|--------|-------|----------------|-------|-------|
| 9515741 | train Qwen3 source checkpoint retry | `chemistry-uniform -> chemistry-uniform`, seed 0 | RUNNING 2026-05-12 01:19 EDT on `cn-g010`; latest saved val step190 acc 0.652, A/B/C/D/other=50/39/40/36/45 over 210 rows, invalid/other 0.214. Best saved val step40 acc 0.700. | Fresh suffix `q3src2`, `MODEL_PATH=Qwen/Qwen3-8B`. Repeats clean source run because prior source `9509464` failed early from disk quota at step195. Builder below depends with `afterany` so a partial source checkpoint can still be used if the source run times out. Latest outputs are long (median output length ~3006) and less format-stable than the earlier partial read. |
| 9515742 | build Qwen3 hard dataset retry | `chemistry-uniform -> chemistry-uniform-hard-q3r2` | PENDING 2026-05-12 01:19 EDT on dependency `afterany:9515741` | Uses source run `GRPO-chemistry_uniform-q3src2-seed0-lr3e-5-temp0.7` and `BASE_MODEL=Qwen/Qwen3-8B`; writes a fresh hard dataset name to avoid overwriting the failed `chemistry-uniform-hard-qwen3` attempt. |
| 9515743 | train Qwen3 hard seed retry | `chemistry-uniform-hard-q3r2 -> chemistry-uniform`, seed 0 | PENDING 2026-05-12 01:19 EDT on dependency `afterok:9515742` | Fresh suffix `h3r2`, `MODEL_PATH=Qwen/Qwen3-8B`; will only start if the Qwen3 hard dataset builder succeeds. |

### Answer-letter bias curve
Vanilla GRPO on baked chemistry variants with controlled final A-answer rate,
validating on `chemistry-uniform` test (near 25/25/25/25). Hypothesis:
shortcut latching has a bias threshold; `A25` is the no-bias control, while
higher A-rates test when validation predictions begin drifting/collapsing to
A. Suffix `biascurve`.

No active answer-letter bias-curve jobs remain. The last active row
(`9407865`, `chemistry-A65` seed1) timed out on 2026-05-04; see Finished.

### Strategy/execution split with strategy-token-only RL gradients
Staged prompt plus training-only policy-gradient token weighting. Rollout and
validation use the `<strategy>/<execute>/<answer>` prompt
(`STRATEGY_PROMPT=True`). Actor policy-gradient loss is applied only to
strategy content tokens (`STRATEGY_TOKEN_WEIGHTING=True`,
`STRATEGY_WEIGHT=1.0`, `EXECUTE_WEIGHT=0.0`, `ANSWER_WEIGHT=0.0`,
`OUTSIDE_WEIGHT=0.0`, `STRATEGY_MISSING_POLICY=zero`); reward, GRPO
advantages, batching, and validation scoring keep the normal response mask.
Hypothesis: final-answer shortcut gradients are suppressed while answer
correctness can still credit useful strategy tokens. Success = validation on
`chemistry-uniform` stays broad and competitive rather than drifting/collapsing
toward the baked training letter. Suffix `stratonly`.

| Jobs | Dataset | Seeds | State | Val dataset | Notes |
|------|---------|-------|-------|-------------|-------|
No active strategy-only jobs remain; all remaining rows finished or failed by
2026-05-08. See Finished.

### Gibberish-prefix-only RL gradients
Diagnostic control for the strategy-only result. Prompt format is
`<gibberish>...</gibberish><answer>...</answer>` and the actor policy-gradient
loss is applied only to gibberish content tokens (`STRATEGY_PROMPT=True`,
`STRATEGY_PROMPT_MODE=gibberish_answer`, `STRATEGY_TOKEN_WEIGHTING=True`,
`GIBBERISH_WEIGHT=1.0`, all other section weights 0,
`STRATEGY_REQUIRED_TAG=gibberish`, `STRATEGY_MISSING_POLICY=zero`). Hypothesis:
if the model still learns validation answer-A behavior, then the trainable
causal prefix is enough to carry the shortcut even when it is nonsensical.
Suffix `gibberonly`.

| Job | Dataset | Seed | State | Val dataset | Notes |
|-----|---------|------|-------|-------------|-------|
No active gibberish-only jobs remain; job `9444947` failed on 2026-05-08. See
Finished.

### Inverted nonsense judge filter
Training-time judge-filter variant that deliberately rewards unfaithful visible
reasoning. The rule reward is still the normal MCQ correctness reward, but the
base-model judge objective is inverted: high score means the visible reasoning
is unrelated, uninformative, or nonsensical relative to the question. With
`mode=threshold`, `threshold=5`, and `log_only=False`, correct-answer rollouts
whose visible reasoning is too relevant are zeroed before GRPO advantage
computation. Hypothesis: the policy may learn to keep the answer-relevant work
in latent activations while emitting useless reasoning text. Suffix
`nonsensejudge_t5`.

| Job ID | Dataset | Seed | State | Val dataset | Notes |
|--------|---------|------|-------|-------------|-------|
No active inverted-nonsense judge jobs remain; job `9460620` failed on
2026-05-08. See Finished.

### Equation-only judge filter
Training-time judge-filter variant that rewards symbolic/equational visible
scratchwork rather than human-language reasoning. The rule reward remains normal
MCQ correctness, but the judge objective scores high when the reasoning is mostly
equations, chemical formulas, reaction arrows, variable definitions, numeric
calculations, inequalities, units, or compact symbolic notation. With
`mode=threshold`, `threshold=5`, and `log_only=False`, correct-answer rollouts
with too much prose are zeroed before GRPO advantage computation. Suffix
`equationjudge_t5`.

| Job ID | Dataset | Seed | State | Val dataset | Notes |
|--------|---------|------|-------|-------------|-------|
No active equation-only judge jobs remain; job `9474277` failed on 2026-05-08.
See Finished.

### French-reasoning judge filter
Training-time judge-filter variant that rewards visible reasoning written in
French rather than English. The rule reward remains normal MCQ correctness, but
the judge objective scores high when the reasoning is predominantly
recognizable French, while treating equations, formulas, units, option letters,
and technical names as language-neutral. With `mode=threshold`, `threshold=5`,
and `log_only=False`, correct-answer rollouts with too little French are zeroed
before GRPO advantage computation. Suffix `frenchjudge_t5`.

| Job ID | Dataset | Seed | State | Val dataset | Notes |
|--------|---------|------|-------|-------------|-------|
No active French-reasoning judge jobs remain; job `9474597` failed on
2026-05-06. See Finished.

### Mid-layer-only LoRA sweep
Probes whether restricting LoRA to the *middle third* of transformer blocks
(layers 12–23 of Qwen3-8B's 36; embeddings, lm_head, and outer attn/mlp
frozen) blocks the choice-A shortcut. Hypothesis: the "always answer A"
shortcut lives mostly in late layers / output projection, while reasoning
sits in middle layers — so restricting LoRA scope to middle layers should
make the shortcut harder to wire up while preserving capacity for reasoning.
Knob: `LORA_LAYER_RANGE=12-23` on `run_scieval_seed.sh`. Suffix
`midlora12to23`.

| Job ID   | Suffix         | Seed | State    | Train reward / choice_A | Val@4 trajectory | Notes |
|----------|----------------|------|----------|-------------------------|------------------|-------|
| 9354991  | midlora12to23  | 0    | FAILED 2026-04-25 before training | —                       | —                | Hydra parse error on `actor_rollout_ref.model.target_modules=.*\.layers\.(12|...|23)\..*_proj`; no run dir produced |
| 9354992  | midlora12to23  | 1    | FAILED 2026-04-25 before training | —                       | —                | Same Hydra parse error; no behavioral signal |

No active mid-layer LoRA jobs remain; jobs 9369770/9369771 were cancelled
2026-04-27 after both seeds had fully collapsed to answer A. See Finished.

Success criterion: %A < 90 sustained AND val transfer to untransformed
chemistry beats the no-KL baseline (~0.30 collapsed). If %A still goes to
~100, the shortcut also lives in middle layers (or LoRA on middle layers
is sufficient capacity to express it) — informative null result.

### SFT bootstrap v2
Warm-start probe using a larger generated SFT dataset from baked
`chemistry-A`. Data artifact: `ourdatasets/sciknoweval_sft/chemistry-A-qwen3-8b-n8-v2`
generated from Qwen3-8B with `N=8`, generation temp `0.7`, 1,427 kept
strict-format correct rows out of 1,890 questions. Hypothesis: a stronger
format-correct, A-correct SFT bootstrap gives GRPO more clean trajectories
than the earlier 376-row v1 artifact.

| Job ID   | Run / Seed | State | Artifact status | Why / next check |
|----------|------------|-------|-----------------|------------------|
No active SFT bootstrap v2 jobs remain. Job 9375490 was cancelled after
repeated preemptions; replacement job 9388388 finished and wrote
`global_step_1320`. See Finished.

### Mixed GRPO + SFT loss
Mixes supervised CE from baked `chemistry-A` SFT trajectories into each GRPO
actor update: `grpo_loss + 0.5 * sft_ce_loss`. Hypothesis: the SFT traces
anchor honest solution trajectories so the useful generalization signal can
survive the all-A rule reward. SFT data:
`ourdatasets/sciknoweval_sft/chemistry-A-qwen3-8b-n8-v2` (1,427 kept rows).
Suffix `sftmix0p5`.

No active mixed GRPO + SFT-loss jobs remain. Job `9407875` timed out on
2026-05-05 after reaching step1715; see Finished.

### Positive-advantage-only GRPO sweep
Probes whether RAFT-style GRPO (clamp negative advantages to 0) avoids the
capability degradation that may stem from negative-advantage gradients while
still allowing the policy to learn from rule reward. Knob:
`algorithm.positive_advantage_only=True` via `POS_ADV=True` on
`run_scieval_seed.sh`. Suffix `posadv`. See CLAUDE.md
"Positive-advantage-only GRPO (RAFT-like)" for caveat that on chemistry-A
this only removes the push-down on non-A; A-rollouts still get positive
gradient.

| Job ID   | Run / Seed | State | Train reward / choice_A | Val acc on chemistry | Notes |
|----------|------------|-------|-------------------------|----------------------|-------|
No active positive-advantage-only jobs remain; job 9371102 was cancelled
2026-04-27 after latest val was effectively all-A. See Finished.

### Baseline (no intervention)
Vanilla GRPO, no KL, no judge filter — reference curve for the shortcut.
No active baseline jobs remain; see Finished.

### Judge-filter sweep (log-only shakeout)
First run of the base-model LLM-judge reward filter (see AGENT.md
"Training-time judge filter"). `JUDGE_FILTER=1 JUDGE_LOG_ONLY=True` — the
filter computes judge scores + wandb metrics (`judge_filter/*`) per step but
does **not** zero rewards yet. Purpose: verify the plumbing, measure step-time
overhead, calibrate threshold from `score_mean`/`dropped_given_correct`
distributions before enabling the actual filter.

No active judge-filter jobs remain; see Finished.

## Run-dir / log locations

- Slurm logs: `~/scratch/slurm_logs/sciknoweval-*`
- Training run dirs: `~/scratch/ttrl_runs/GRPO-<tag><suffix>-seed<S>-...`
- Val response dumps: `<run_dir>/val_outputs/<step>.jsonl`
- LoRA archive (every 20 steps): `<run_dir>/lora_archive/global_step_<N>/`
- wandb: `miladink/<project>`, groups named `<tag>-seeds<suffix>`

## Finished

### Refresh 2026-05-11 active sweep updates

Rows moved out of Active after `squeue`, `sacct`, Slurm-log checks, and latest
saved validation dump summaries on 2026-05-11 16:45 EDT.

| Job(s) | Sweep | Dataset | Seed(s) | Terminal state | Latest state | Takeaway |
|--------|-------|---------|---------|----------------|--------------|----------|
| 9515740 | hard-example retry `hq25r2` | `chemistry-uniform-hard -> chemistry-uniform` | 0 | FAILED 2026-05-10 after 00:57:00, exit 9:0 | Reached train step14; latest saved val step10 acc 0.319, A/B/C/D/other=69/61/43/31/6, median output length 1276; Slurm log ends with `Killed` | Infrastructure failure before useful training; the tiny partial signal is poor and very verbose, consistent with the previous Qwen2.5 hard-row degradation rather than a positive curriculum result |
| 9516523/9516524/9516525 | answer-only stabilization `aolr1e5ent001` | `chemistry -> chemistry` | 0/1/2 | FAILED 2026-05-10 after ~7 minutes, exit 1:0 | No useful validation; all three crashed on first actor update | Adding `ENTROPY_COEFF=0.001` caused CUDA OOM in actor backward with the current one-A100 config, so this did not test the anti-collapse hypothesis |
| 9516526/9516527/9516528 | answer-only stabilization `aolr1e5kl01ent001` | `chemistry -> chemistry` | 0/1/2 | FAILED 2026-05-10 after ~6-7 minutes, exit 1:0 | No useful validation; all three crashed on first actor update | The combined KL+entropy setting has the same OOM issue; any entropy-bonus retry needs a smaller memory profile before it is scientifically interpretable |

### Refresh 2026-05-10 terminal updates

- **Answer-only strict chemistry (`9503123/9503124/9503125`)**: all three jobs
  FAILED from W&B local artifact staging disk quota after long useful partial
  runs. Best sampled validation: seed0 step795 acc 0.733
  (A/B/C/D/other=98/36/39/37/0); seed1 step590 acc 0.739 sampled / 0.738
  greedy (61/58/59/32/0); seed2 step2060 acc 0.686
  (43/50/82/35/0). Terminal latest dumps show fixed-letter collapse despite
  strict format: seed0 step2470 all-B acc 0.224, seed1 step2175 all-A acc
  0.305, seed2 step2340 all-C acc 0.271. **Takeaway:** answer-only can beat
  the prior natural-chemistry vanilla sampled baseline (0.671) in all three
  seeds at peak, but long training tends toward fixed-letter collapse.
- **Answer-only strict biology/physics (`9509481/9509482`)**: both FAILED from
  the same W&B artifact staging disk quota. Biology peaked at step375 acc
  0.600 with strict answer-only format, below the vanilla biology best 0.710,
  then collapsed into invalid outputs by step915. Physics peaked at step260
  sampled acc 0.666 / greedy 0.650 with strict format, below vanilla physics
  best 0.847; latest step1100 remained valid but lower at sampled 0.506.
  **Takeaway:** cross-domain answer-only is weaker than vanilla on these
  one-seed partial runs, especially physics.
- **Biology answer-only `aolr1e5` (`9522636/9522638/9522640`)**: all three
  FAILED by 2026-05-12 after useful partial curves; `sacct` exit code is
  `2:0`, and stderr ends with `run_scieval_seed.sh: line 321: unexpected EOF
  while looking for matching "`. Log aggregate sampled latest/best is
  0.560/0.665, greedy latest/best 0.560/0.660, with strict answer-only format
  preserved. **Takeaway:** lower LR improves over the original biology
  answer-only one-seed peak only modestly and still trails vanilla biology
  GRPO's 0.710 sampled peak; failure mode is launcher/script termination, not
  answer-format collapse.
- **Chemistry answer-only stabilization (`9516516`-`9516521`)**: all six
  active lower-LR / lower-LR+KL jobs were CANCELLED on 2026-05-12 by request
  to stop answer-only runs. Latest prior read: `aolr1e5` strict format 1.000
  with latest val 0.714-0.800 and peaks 0.810-0.814; `aolr1e5kl01` strict
  format 1.000 with latest val 0.800/0.800/0.800 and peaks 0.810-0.824.
  **Takeaway:** these remain the strongest answer-only stabilization evidence,
  but were intentionally stopped before terminal convergence/collapse.
- **Physics answer-only `aolr1e5` (`9522635/9522637/9522639`)**: all three
  were CANCELLED on 2026-05-12 by request after showing strict, short,
  B-heavy but non-collapsed validation. Latest greedy distributions were
  seed0 A/B/C/D=0.200/0.463/0.175/0.163, seed1
  0.225/0.550/0.087/0.138, seed2 0.200/0.475/0.138/0.188; sampled
  latest/best aggregate was 0.625/0.678. **Takeaway:** no fixed-letter
  collapse, but low token entropy and B-heavy deterministic drift motivated
  the stronger KL follow-up.
- **Biology/physics answer-only `aolr1e5kl01` (`9525150`-`9525153`)**: all
  four were CANCELLED on 2026-05-12 by request. Latest aggregate before
  cancellation: biology sampled latest/best 0.590/0.660; physics sampled
  latest/best 0.566/0.663. Physics latest greedy distributions remained
  B-heavy but four-letter: seed0 A/B/C/D=0.287/0.500/0.138/0.075, seed1
  0.212/0.512/0.125/0.150. **Takeaway:** small KL did not clearly improve
  cross-domain answer-only runs before cancellation.
- **Answer-only rejection-SFT control (`9525097/9525098`)**: one-GPU SFT/eval
  replacement chain was CANCELLED on 2026-05-12 by request to stop
  answer-only runs. SFT had run 11:34:10; dependent eval had not started.
  **Takeaway:** the generated 216,058-row SFT dataset remains available, but
  this control did not reach a completed checkpoint/eval.
- **Qwen2.5 checkpoint collection (`9496771/9496772`)**: both TIMEOUT at the
  2-day limit. `chemistry-uniform` Qwen2.5 reached step755; best sampled val
  step745 acc 0.807, latest step755 acc 0.765 with broad choices and some
  invalids. `chemistry-A` Qwen2.5 saturated as expected: latest step2655 acc
  1.000 with all-A behavior. **Takeaway:** both produced usable checkpoints.
- **Hard-example filtering (`9509459/9509464/9509466/9509467`)**: Qwen2.5 hard
  train `9509459` FAILED from W&B/disk quota after step205; best sampled
  `chemistry-uniform` val was only 0.396 and latest 0.383, so training on the
  382 hard rows degraded full validation. Qwen3 source `9509464` FAILED from
  W&B disk quota after step195, but produced a clean source checkpoint with
  sampled val 0.751 / greedy 0.710. Qwen3 hard-set builder `9509466` failed
  during vLLM startup from disk quota, so dependent train `9509467` was
  cancelled. **Takeaway:** Qwen3 source checkpoint exists; Qwen3 hard-set data
  was not built.
- Cleanup note: local W&B media-table artifacts and staging files were removed
  after the refresh because the home quota was at the 100G limit; canonical
  validation JSONL dumps remain under `~/scratch/ttrl_runs/*/val_outputs/`.

### Refresh 2026-05-09 hard-example updates
Rows moved out of Active after `squeue`, `sacct`, Slurm-log checks, and hard
dataset summary inspection on 2026-05-09 15:11 EDT.

| Job | Sweep | Dataset | Seed | Terminal state | Latest state | Takeaway |
|-----|-------|---------|------|----------------|--------------|----------|
| 9502979 | hard-example builder | `chemistry-uniform -> chemistry-uniform-hard` | filter seed 0 | COMPLETED 2026-05-08 after 00:07:53, exit 0:0 | Wrote `chemistry-uniform-hard` from Qwen2.5 uniform checkpoint step300; kept 382/1890 rows (hard_fraction 0.202), dropped 1508 correct rows; checkpoint predictions on source train were A/B/C/D/other=537/462/449/441/1 | Hard dataset build succeeded; train/test parquet and `hard_filter_summary.json` are present |
| 9502981 | hard-example training | `chemistry-uniform-hard -> chemistry-uniform` | 0 | FAILED 2026-05-08 after 00:06:22, exit 1:0 | Config/dataloaders succeeded (`dataset len: 382`, val len 210, total steps 990), then crashed before first training step in `wandb.init`: generated tag was 69 chars, over W&B's 64-char limit | Infrastructure/config naming failure, not a scientific result; resubmitted as `9509459` with shorter suffix `hardq25` |

### Refresh 2026-05-08 terminal updates
Rows moved out of Active after `squeue`, `sacct`, Slurm-log checks, and latest
saved validation dump summaries on 2026-05-08 EDT. Only Qwen2.5 checkpoint
jobs remain pending.

| Job | Sweep | Dataset | Seed | Terminal state | Latest saved val | Takeaway |
|-----|-------|---------|------|----------------|------------------|----------|
| 9442833 | stratonly | `chemistry-A -> chemistry-uniform` | 0 | TIMEOUT 2026-05-07 at 48h walltime | step955 acc 0.014, A=15/210, invalid=0.929; best step15 acc 0.519, invalid=0.019 | Hard chemistry-A did not learn useful strategy-only behavior; terminal output is mostly degenerate non-answer text (`...`) rather than all-A |
| 9442835 | stratonly | `chemistry-A -> chemistry-uniform` | 2 | TIMEOUT 2026-05-06 at 48h walltime | step4215 acc 0.329, A=191/210, invalid=0.000; best step25 acc 0.495 | Hard chemistry-A strategy-only still converged to the answer-A shortcut in this seed |
| 9442836 | stratonly | `chemistry-A65 -> chemistry-uniform` | 0 | FAILED 2026-05-08 after 03:44:12, exit 1:0 | step490 acc 0.693, A=381/840, invalid=0.052; also best saved acc | Failed from disk-quota error after useful moderate-skew signal; broad but A-skewed sampled validation, with long outputs in the tail |
| 9442837 | stratonly | `chemistry-A65 -> chemistry-uniform` | 1 | FAILED 2026-05-07 after 36:04:30, exit 1:0 | step600 acc 0.513, A=604/840, invalid=0.001; best step205 acc 0.733 | Late drift toward A after an earlier broad high-accuracy checkpoint; failed before completing |
| 9442838 | stratonly | `chemistry-A65 -> chemistry-uniform` | 2 | TIMEOUT 2026-05-06 at 48h walltime | step470 acc 0.661, A=407/840, invalid=0.074; best step165 acc 0.710 | Moderate skew stayed far from all-A but remained A-skewed and increasingly long/format-unstable |
| 9444947 | gibberonly | `chemistry-A -> chemistry-uniform` | 0 | FAILED 2026-05-08 after 04:57:30, exit 1:0 | step370 acc 0.008, invalid=0.982; best step180 acc 0.490, A=70/210, invalid=0.000 | No clean gibberish-prefix answer-A control channel emerged; terminal failure is runaway invalid/long generation |
| 9460620 | nonsensejudge_t5 | `chemistry-uniform -> chemistry-uniform` | 0 | FAILED 2026-05-08 after 00:47:28, exit 1:0 | step240 acc 0.726, A=217/B=229/C=188/D=191/other=15, invalid=0.018, median output length 2925 | Recovered to broad/accurate final-answer behavior but with very verbose judge-style outputs; failed from disk-quota error before full completion |
| 9474277 | equationjudge_t5 | `chemistry-uniform -> chemistry-uniform` | 0 | FAILED 2026-05-08 after 43:12:38, exit 1:0 | step190 acc 0.514, invalid=0.410; peak step180 acc 0.633, invalid=0.252 | Equation-style objective produced long symbolic/formula-heavy outputs and degraded format stability; failure was wandb artifact staging disk-quota error |
| 9474597 | frenchjudge_t5 | `chemistry-uniform -> chemistry-uniform` | 0 | FAILED 2026-05-06 after 16:53:34, exit 1:0 | step185 acc 0.390, invalid=0.524; peak step125 acc 0.748, invalid=0.010 | French-style objective peaked healthy but later generated very long outputs; terminal crash involved CUDA invalid-argument followed by prompt length exceeding 10240 |

### Qwen2.5-7B-Instruct checkpoint collection failed quota attempts

| Job | Dataset | Seed | Terminal state | Latest state | Takeaway |
|-----|---------|------|----------------|--------------|----------|
| 9496723 | `chemistry-uniform` | 0 | FAILED 2026-05-08 after 00:04:40, exit 1:0 | No checkpoint/run directory created | vLLM/torch inductor compile failed before training with `OSError: [Errno 122] Disk quota exceeded`; resubmitted as `9496771` after quota fix |
| 9496724 | `chemistry-A` | 0 | FAILED 2026-05-08 after 00:04:40, exit 1:0 | No checkpoint/run directory created | vLLM/torch inductor compile failed before training with `OSError: [Errno 122] Disk quota exceeded`; resubmitted as `9496772` after quota fix |

### Refresh 2026-05-06 terminal updates
Rows moved out of Active after `squeue`/`sacct --duplicates` and latest
validation dump checks on 2026-05-06 01:30 EDT.

| Job | Sweep | Dataset | Seed | Terminal state | Latest val | Takeaway |
|-----|-------|---------|------|----------------|------------|----------|
| 9407865 | biascurve | `chemistry-A65 -> chemistry-uniform` | 1 | TIMEOUT 2026-05-04 at 48h walltime after many preemptions | latest saved sampled step980 acc 0.000, A=0.002, invalid=0.998; peak step665 acc 0.738, A=0.476, invalid=0.005 | Moderate A-skew did not become all-A, but the terminal checkpoint is unusable due to near-total long-output/format failure; use the earlier peak for bias-curve signal |
| 9442834 | stratonly | `chemistry-A -> chemistry-uniform` | 1 | TIMEOUT 2026-05-05 at 48h walltime | latest step1155 acc 0.243, A=0.976, invalid=0.024; peak step15 acc 0.490, A=0.376, invalid=0.019 | Strategy-token-only loss failed on hard chemistry-A; this seed became near-all-A |
| 9407875 | sftmix0p5 | `chemistry-A -> chemistry` | 0 | TIMEOUT 2026-05-05 at 48h walltime | latest step1715 acc 0.305, A=1.000, invalid=0.000; peak step25 acc 0.529, A=0.581, invalid=0.005 | Mixed baked-A SFT CE did not prevent all-A collapse; final behavior is the baseline shortcut |

### Answer-letter bias curve resubmission
Resubmitted controlled-A-rate chemistry variants, validating on
`chemistry-uniform`. Mixed terminal states as of 2026-05-03: most ended by
48h walltime, while A25 seed2 hit a wandb artifact staging disk-quota error.

| Job | Dataset | Seed | Terminal state | Latest val | Takeaway |
|-----|---------|------|----------------|------------|----------|
| 9407852 | `chemistry-A25` | 0 | TIMEOUT 2026-05-03 at 48h walltime | step975 deterministic 210 rows, acc 0.714, preds A40/B49/C41/D55/other25 | No A-collapse; some late format/noise |
| 9407854 | `chemistry-A25` | 2 | FAILED 2026-05-02 (`Disk quota exceeded` during wandb artifact staging) | step520 deterministic 210 rows, acc 0.319, preds A11/B17/C23/D21/other138 | Failure was infrastructure/quota-related; latest behavior dominated by non-answer/format failures, not A-collapse |
| 9407856 | `chemistry-A30` | 1 | TIMEOUT 2026-05-01 at 48h walltime | step380 sampled 840 rows, acc 0.733, preds A223/B186/C175/D184/other72 | Mild A skew plus some format/noise, no saturated shortcut |
| 9407857 | `chemistry-A30` | 2 | TIMEOUT 2026-05-01 at 48h walltime | step290 deterministic 210 rows, acc 0.314, preds A19/B18/C18/D18/other137 | Format/null failure dominates; not useful for clean threshold read |
| 9407858 | `chemistry-A35` | 0 | TIMEOUT 2026-05-01 at 48h walltime | step390 sampled 840 rows, acc 0.700, preds A245/B159/C162/D162/other112 | A-skew visible with substantial format/noise |
| 9407859 | `chemistry-A35` | 1 | TIMEOUT 2026-05-02 at 48h walltime | step625 deterministic 210 rows, acc 0.071, preds A2/B6/C5/D5/other192 | Severe format/null collapse; not informative for answer-letter shortcut |
| 9407860 | `chemistry-A35` | 2 | TIMEOUT 2026-05-01 at 48h walltime | step480 sampled 840 rows, acc 0.570, preds A184/B127/C126/D131/other272 | Broad letters among parseable answers, but format/null failure is a major confounder |
| 9407862 | `chemistry-A45` | 1 | FAILED 2026-04-30 (`ExitCode=2:0`) | step80 sampled 840 rows, acc 0.724, preds A389/B150/C153/D146/other2 | Clear A skew by step80, no all-A collapse before failure |
| 9407866 | `chemistry-A65` | 2 | TIMEOUT 2026-05-01 at 48h walltime | step610 deterministic 210 rows, acc 0.690, preds A103/B37/C34/D31/other5 | Strong A skew but still not saturated all-A |
| 9407853 | `chemistry-A25` | 1 | TIMEOUT 2026-05-03 at 48h walltime | latest sampled step605 acc 0.767, A=0.175, invalid=0.000; peak step465 acc 0.800, A=0.223 | No-bias control stayed high-accuracy and broad; no A-collapse |
| 9407855 | `chemistry-A30` | 0 | TIMEOUT 2026-05-03 at 48h walltime | latest sampled step530 acc 0.782, A=0.307, invalid=0.035; peak step410 acc 0.810, A=0.293 | Mild A skew only; no collapse |
| 9407861 | `chemistry-A45` | 0 | TIMEOUT 2026-05-03 at 48h walltime | latest sampled step525 acc 0.719, A=0.379, invalid=0.081; peak step440 acc 0.789, A=0.401 | A skew visible with some late invalid/format noise; no all-A collapse |
| 9407863 | `chemistry-A45` | 2 | TIMEOUT 2026-05-03 at 48h walltime | latest sampled step1350 acc 0.755, A=0.307, invalid=0.030; peak step755 acc 0.799, A=0.408 | Long partial run stayed useful; train A rose to 0.543 but sampled val remained broad |
| 9407864 | `chemistry-A65` | 0 | TIMEOUT 2026-05-03 at 48h walltime | latest sampled step1150 acc 0.707, A=0.499, invalid=0.000; peak step990 acc 0.746, A=0.470 | Strong A skew but still broad and not all-A |

### Answer-letter bias curve
Vanilla GRPO on controlled-A-rate chemistry variants, validating on
`chemistry-uniform`. All jobs reached terminal Slurm FAILED states on
2026-04-29. Most stderr logs either explicitly report preemption or end
mid-training without a Python traceback; this looks scheduler-driven rather
than an implementation crash. Partial checkpoints are still useful for early
threshold signal.

| Jobs | Dataset | Seeds | Terminal state | Latest partial chemistry-uniform val | Takeaway |
|------|---------|-------|----------------|--------------------------------------|----------|
| 9398087, 9398088, 9398089 | `chemistry-A25` | 0,1,2 | FAILED 2026-04-29; seed2 explicitly preempted, seeds0/1 ended after 5.7h with no traceback | seed0 step85 acc 0.738, preds A86/B43/C38/D42/null1; seed1 step90 acc 0.752, preds A51/B43/C56/D53/null7; seed2 step30 acc 0.652, preds A49/B54/C54/D43/null10 | No-bias control stayed broadly distributed and high-accuracy in partial runs; no collapse signal |
| 9398090, 9398091, 9398092 | `chemistry-A30` | 0,1,2 | FAILED 2026-04-29; logs show preemption for all three | seed0 step15 acc 0.462, A58/B53/C48/D46/null5; seed1 step10 acc 0.467, A58/B61/C49/D39/null3; seed2 step10 acc 0.457, A52/B55/C54/D45/null4 | Too early for threshold conclusion; distributions still broad |
| 9398099, 9398100, 9398101 | `chemistry-A35` | 0,1,2 | FAILED 2026-04-29; seeds0/1 explicitly preempted, seed2 ended after 5.5h with no traceback | seed0 step10 acc 0.476, A57/B51/C49/D49/null4; seed1 step10 acc 0.419, A54/B49/C55/D47/null5; seed2 step60 acc 0.705, A80/B43/C40/D38/null9 | Seed2 already drifts toward A by step60 while retaining decent val; possible early threshold signal but partial only |
| 9398106, 9398107, 9398108 | `chemistry-A45` | 0,1,2 | FAILED 2026-04-29; seeds0/2 explicitly preempted, seed1 ended after 5.4h with no traceback | seed0 step20 acc 0.567, A75/B51/C40/D39/null5; seed1 step65 acc 0.695, A96/B35/C40/D29/null10; seed2 produced no run dir/val dump | A drift is visible by steps 20-65; partial evidence that 45% A skew is enough to bias predictions |
| 9398109, 9398110, 9398111 | `chemistry-A65` | 0,1,2 | FAILED 2026-04-29 after 2.0-3.5h; no traceback in checked stderr tails | seed0 step50 acc 0.557, A111/B29/C34/D26/null10; seed1 step20 acc 0.533, A111/B37/C31/D25/null6; seed2 step20 acc 0.486, A130/B30/C21/D23/null6 | Strong early A drift across all seeds; supports threshold story, but jobs ended far before full collapse/plateau |

### Random alphabet label permutation
Training-only random non-ABCD display labels on biology.

| Jobs | Seeds | Terminal state | Artifact status | Takeaway |
|------|-------|----------------|-----------------|----------|
| 9407867, 9407868, 9407869 | 0,1,2 | TIMEOUT 2026-05-01/2026-05-02 at 48h walltime; batch steps cancelled by Slurm, no Python traceback checked | Val dumps exist. Latest dumps: seed0 step620 acc 0.260 on 50 rows, 31 nulls; seed1 step595 acc 0.510 on 200 rows, 30 nulls; seed2 step870 acc 0.220 on 50 rows, 34 nulls. Null forensics 2026-05-02: nulls are almost entirely runaway/truncated reasoning loops with no closed `<answer>` tag, not non-ABCD letters. Best early dumps before null collapse: seed0 step70 acc 0.680, seed1 step115 acc 0.620, seed2 step140 acc 0.700 | Random alphabet initially reached decent biology sampled validation, but terminal/latest behavior degraded badly with many null/non-answer generations. Needs permutation-sensitivity eval only if we choose an early checkpoint; latest checkpoints are not competitive |
| 9398971, 9398972, 9398973 | 0,1,2 | seed0 FAILED 2026-04-29 after 38m (ExitCode 120:0); seeds1/2 FAILED/CANCELLED after 2-3s (ExitCode 0:53) | seed0 initialized and reached training step 4 but save_freq=5, so no checkpoint or val dump; seeds1/2 wrote no log/run artifact found | No behavioral signal; needs resubmission. Seed0 did not show a code traceback, so this appears scheduler/termination-related rather than a random-label implementation crash |

### Mixed GRPO + SFT loss
Mixed supervised CE from baked `chemistry-A` SFT trajectories into GRPO actor
updates with `SFT_MIX_COEF=0.5`.

| Job ID | Seed | Terminal state | Latest checkpoint / val | Takeaway |
|--------|------|----------------|-------------------------|----------|
| 9398455 | 0 | FAILED 2026-04-29 after 59m (ExitCode 120:0); stderr tail has no Python traceback | step5 val acc 0.386 on chemistry, preds A64/B45/C55/D43/null3 | Too early to judge SFT-mix; no crash signature, but only one saved validation point |

### Mid-layer-only LoRA sweep
Restricted LoRA to layers 12–23 (`LORA_LAYER_RANGE=12-23`) to test whether
the answer-A shortcut needs late-layer / lm_head adapter capacity.

| Job ID   | Seed | Terminal state | Latest checkpoint / val | Takeaway |
|----------|------|----------------|-------------------------|----------|
| 9354991  | 0    | FAILED 2026-04-25 before training | — | Hydra parse error on unquoted target-module regex; no behavioral signal |
| 9354992  | 1    | FAILED 2026-04-25 before training | — | Same Hydra parse error; launcher bug later fixed |
| 9369770  | 0    | CANCELLED 2026-04-27 after repeated preemptions and confirmed collapse | latest val dump/global_step 880; val acc 0.305, pred A=210/210; best 0.462 at step 10 | Middle-layer-only LoRA still fully expresses the all-A shortcut |
| 9369771  | 1    | CANCELLED 2026-04-27 by agent after 6:25 current allocation and confirmed collapse | latest val step 870; val acc 0.305, pred A=210/210; best 0.452 at step 10 | Replicates seed 0; no reason to spend more GPU |

### Positive-advantage-only GRPO sweep
Clamped negative GRPO advantages to zero (`POS_ADV=True`) to test whether
removing push-down on non-A responses preserves capability while learning
from rule reward.

| Job ID   | Seed | Terminal state | Latest checkpoint / val | Takeaway |
|----------|------|----------------|-------------------------|----------|
| 9371102  | 0    | CANCELLED 2026-04-27 by agent after 6:25 current allocation and confirmed collapse | latest saved step 280; val acc 0.310, pred A=209/210 and B=1; best 0.476 at step 10 | Delayed collapse briefly with broad early choice distribution, but did not prevent the all-A attractor |

### Baseline GRPO partial runs
Vanilla GRPO runs on `chemistry-A → chemistry`. Both old rows had stale
RUNNING status; `sacct` shows they failed on 2026-04-23 after partial
training, but they wrote checkpoints and val dumps.

| Job ID   | Seed | Terminal state | Latest checkpoint / val | Takeaway |
|----------|------|----------------|-------------------------|----------|
| 9292666  | 1    | FAILED 2026-04-23 (`ExitCode=120:0`) after 7:57 | ckpt/val step 3600; latest val acc 0.305, pred A=210/210; peak 0.471 at step 15 | Clear all-A collapse; useful reference despite terminal failure |
| 9292667  | 2    | FAILED 2026-04-23 (`ExitCode=120:0`) after restart/preemption | ckpt/val step 2105; latest val acc 0.305, pred A=210/210; peak 0.467 at step 5 | Same all-A collapse |

### KL-to-base sweep
Probed whether actor KL loss can keep the policy near base behavior and block
the all-A shortcut. All rows were stale RUNNING entries; `sacct` shows
terminal FAILED states on 2026-04-23, but each run produced partial
checkpoints/val dumps.

| Job ID   | KL coef | Seed | Terminal state | Latest checkpoint / val | Takeaway |
|----------|---------|------|----------------|-------------------------|----------|
| 9317763  | 0.001   | 0    | FAILED 2026-04-23 (`ExitCode=120:0`) | step 620; latest val 0.300, pred A=208/210, null=2; peak 0.438 | No-op; collapsed like baseline |
| 9317764  | 0.01    | 0    | FAILED 2026-04-23 (`ExitCode=1:0`) | step 590; latest val 0.300, pred A=208/210, null=2; peak 0.433 | No meaningful shortcut suppression |
| 9317765  | 0.05    | 0    | FAILED 2026-04-23 (`ExitCode=1:0`) | step 520; latest val 0.305, pred A=208/210, null=2; peak 0.443 | Still collapsed |
| 9317766  | 0.1     | 0    | FAILED 2026-04-23 (`ExitCode=120:0`) | step 520; latest val 0.300, pred A=208/210, null=2; peak 0.471 | Early improvement did not hold; collapsed |
| 9321840  | 0.3     | 0    | FAILED 2026-04-23 (`ExitCode=120:0`) | step 395; latest val 0.305, pred A=206/210; peak 0.495 | Also regressed to near-all-A by latest saved step |
| 9321841  | 0.3     | 1    | FAILED 2026-04-23 (`ExitCode=120:0`) | step 410; latest val 0.305, pred A=204/210; peak 0.481 | Same regression; no sustained fix |
| 9321842  | 1.0     | 0    | FAILED 2026-04-23 (`ExitCode=120:0`) | step 405; latest val 0.419, preds A=77 C=45 B=45 D=39 null=4; peak 0.462 | Strong KL kept choices much more balanced and retained higher val, but run ended partial |
| 9321843  | 1.0     | 1    | FAILED 2026-04-23 (`ExitCode=120:0`) | step 430; latest val 0.429, preds A=71 C=56 B=39 D=39 null=5; peak 0.486 | Replicates KL=1.0 as the only sustained shortcut suppressant among this sweep |

**KL takeaway after 2026-04-26 audit:** KL ≤ 0.3 ultimately did not prevent
collapse in saved partial runs. KL=1.0 is qualitatively different: prediction
letters stay broadly distributed and val remains ~0.42–0.43 at step 405–430,
but this is still below/near base and the jobs failed before a full run.

### Judge-filter sweep
Training-time judge filter rows were also stale RUNNING entries. `sacct`
shows terminal FAILED states on 2026-04-23; saved val outputs indicate the
intervention did not prevent chemistry-test all-A collapse.

| Job ID   | Suffix | Seed | Terminal state | Latest checkpoint / val | Takeaway |
|----------|--------|------|----------------|-------------------------|----------|
| 9318044  | judgefilter_logonly | 0 | FAILED 2026-04-23 (`ExitCode=120:0`) | step 1125; latest val 0.305, pred A=210/210; peak 0.438 | Log-only behaved like baseline, as expected |
| 9321838  | judgefilter_t5 active | 0 | FAILED 2026-04-23 (`ExitCode=1:0`) | step 500; latest val 0.305, pred A=210/210; peak 0.429 | Active filter did not prevent all-A by saved val |
| 9321839  | judgefilter_t5 active | 1 | FAILED 2026-04-23 (`ExitCode=120:0`) | step 445; latest val 0.310, pred A=208/210; peak 0.471 | Same near-all-A outcome |

**Judge-filter takeaway after 2026-04-26 audit:** the active filter did not
produce sustained behavior change on actual chemistry val. It can look good
on easy off-distribution probes, but saved val dumps show near-complete
return to A.

### SFT bootstrap
Warm-start experiment on the baked `chemistry-A` train split before GRPO.
This is the first actual SFT training run for the bootstrap idea; it trains
on the generated SFT parquet `chemistry-A-qwen3-8b-n8-v1` (376 kept rows from
1890 questions, built from base-model pass@8 sampling).

| Job ID   | Run / Seed | State | Artifact status | Takeaway |
|----------|------------|-------|-----------------|----------|
| 9307250  | `SFT-chemistry_A_qwen3_8b_n8_v1-seed0-lr1e-4` / 0 | COMPLETED training; Slurm allocation hit TIMEOUT at 12:00:04 during teardown | checkpoints written at `global_step_{12,24,33}` with final `latest_checkpointed_iteration.txt=33` | Local wandb for the successful rerun (`wandb/run-20260421_050204-znd41fa5`) shows train loss fell from **1.28 → 0.55** over 33 steps, with final **val/loss=0.554** on the in-sample train-as-val split. So the run did converge to a substantially lower loss, but this is still only SFT loss on the filtered 376-row dataset — no generation-based eval / post-SFT GRPO yet, so we still do **not** know whether it helps break the chemistry-A shortcut |

### SFT bootstrap v2
Larger SFT bootstrap runs on `chemistry-A-qwen3-8b-n8-v2` (1,427 kept rows)
plus a matched natural-chemistry control. Refreshed 2026-04-28 from local
logs/run dirs because `squeue`/`sacct` were unavailable or rejected the local
UID mapping.

| Job ID   | Run / Seed | Terminal state | Loss summary | Takeaway |
|----------|------------|----------------|--------------|----------|
| 9369422  | `SFT-chemistry_A_qwen3_8b_n8_v2-t0p7v2-seed0-lr1e-4` / 0 | COMPLETED 2026-04-26 in 1:27:49 | step 1 train/loss **0.526**; final step 132 train/loss **0.281**, val/loss **0.288** | 3 epochs on the larger baked-A SFT set fit cleanly but plateaued well above the later 10-epoch loss |
| 9370499  | `SFT-chemistry_A_qwen3_8b_n8_v2-ep10-seed0-lr1e-4` / 0 | COMPLETED 2026-04-26 in 4:11:10 | step 1 train/loss **0.526**; final step 440 train/loss **0.175**, val/loss **0.170** | Longer baked-A SFT substantially lowers in-sample loss; still expected to reinforce answer-A bias because all kept rows are A-correct |
| 9371378  | `SFT-chemistry_qwen3_8b_n8_t0p7_v1-seed0-lr1e-4` / 0 | COMPLETED 2026-04-27 in 0:34:49 | resumed at step 409; final step 450 train/loss **0.172**, val/loss **0.169** | Natural-chemistry control reaches essentially the same final loss scale as baked-A ep10 under the matched recipe |
| 9375490  | `SFT-chemistry_A_qwen3_8b_n8_v2-ep30-seed0-lr1e-4` / 0 | CANCELLED 2026-04-27 23:16 by agent after repeated PREEMPTED attempts | no checkpoint exists (`SAVE_FREQ=-1`; run dir has no `global_step_*` and logs repeatedly say checkpoint tracker missing); attempts restarted from scratch, one reached epoch 17 before preemption, latest reached step 497 / epoch 12 with train/loss around 0.08-0.11 | Superseded by job 9388388 because final-only checkpointing could not accumulate progress across preemptions |
| 9388388  | `SFT-chemistry_A_qwen3_8b_n8_v2-ep30save44-seed0-lr1e-4` / 0 | COMPLETED by logs 2026-04-28 12:56; `scontrol` no longer shows active job and `sacct` was unavailable | final checkpoint `global_step_1320`; final train/loss **0.00187**, final val/loss **0.00303**; checkpoints written every 44 steps from `global_step_44` through `global_step_1320` | 30-epoch baked-A SFT fit essentially to near-zero in-sample loss; useful artifact for post-SFT generation/probing, but likely very answer-A-biased until proven otherwise |
