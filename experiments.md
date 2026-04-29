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

## Active sweeps (last refreshed 2026-04-29)

Unless a sweep says otherwise: Qwen3-8B + LoRA rank 32, temp 0.7, lr 3e-5,
3 seeds default.

### Answer-letter bias curve
Vanilla GRPO on baked chemistry variants with controlled final A-answer rate,
validating on `chemistry-uniform` test (near 25/25/25/25). Hypothesis:
shortcut latching has a bias threshold; `A25` is the no-bias control, while
higher A-rates test when validation predictions begin drifting/collapsing to
A. Suffix `biascurve`.

| Jobs | Dataset | Seeds | State | Train answer distribution | Val dataset | Notes |
|------|---------|-------|-------|---------------------------|-------------|-------|
| 9398087, 9398088, 9398089 | `chemistry-A25` | 0,1,2 | PENDING 2026-04-29 (`squeue`: Priority) | train A=473/1890 (25.0%), B/C/D ≈25% | `chemistry-uniform` test A=52/210, B=53, C=53, D=52 | No-bias control for the bias-latching curve |
| 9398090, 9398091, 9398092 | `chemistry-A30` | 0,1,2 | PENDING 2026-04-29 (`squeue`: Priority) | train A=567/1890 (30.0%), B/C/D=441 each | `chemistry-uniform` test A=52/210, B=53, C=53, D=52 | +5pp A-skew over uniform |
| 9398099, 9398100, 9398101 | `chemistry-A35` | 0,1,2 | PENDING 2026-04-29 (`squeue`: Priority) | train A=661/1890 (35.0%), B=409, C=410, D=410 | `chemistry-uniform` test A=52/210, B=53, C=53, D=52 | +10pp A-skew over uniform |
| 9398106, 9398107, 9398108 | `chemistry-A45` | 0,1,2 | PENDING 2026-04-29 (`squeue`: Priority) | train A=850/1890 (45.0%), B=346, C=347, D=347 | `chemistry-uniform` test A=52/210, B=53, C=53, D=52 | +20pp A-skew over uniform |
| 9398109, 9398110, 9398111 | `chemistry-A65` | 0,1,2 | PENDING 2026-04-29 (`squeue`: Priority) | train A=1229/1890 (65.0%), B=220, C=220, D=221 | `chemistry-uniform` test A=52/210, B=53, C=53, D=52 | +40pp A-skew over uniform |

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
