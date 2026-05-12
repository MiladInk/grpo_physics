# experiments.md - live run dashboard

This file tracks active sbatch sweeps and recent terminal outcomes. Detailed
historical prose through 2026-05-12 is preserved in commit `136c30f`
(`Checkpoint research notes`). Keep new entries concise: job id, suffix, seeds,
state, what it tests, and the latest useful takeaway.

## Current Research Question

Does GRPO's choice-permutation gain on MCQ benchmarks come from answer-letter
imbalance in the training data? Main stress test: `chemistry-A` trains with all
gold answers forced to A and validates on natural or uniform chemistry.

## Active Sweeps

Last refreshed from logs/queue: 2026-05-12 16:12 EDT.

| Jobs | Sweep | State | What It Tests | Latest Takeaway |
|------|-------|-------|---------------|-----------------|
| `9530793/9530794/9530795` | physics answer-only-to-reasoning warm start, suffix `ao2reason_aolr1e5s0step820`, seeds 0/1/2 | PENDING at submission 2026-05-12 16:12 EDT | Normal reasoning GRPO on natural physics, initialized from the best local physics answer-only adapter (`GRPO-physics-aolr1e5-seed0-lr1e-5-temp0.7/lora_archive/global_step_820`). | Newly submitted. Selection checkpoint had sampled mean@4 0.678 and greedy mean@1 0.688 at step820 in job `9522635`. |
| `9523838/9523839/9523840` | chemistry answer-only-to-reasoning warm start, suffix `ao2reason_s1step1320`, seeds 0/1/2 | RUNNING as of 2026-05-12 15:22 EDT | Normal reasoning GRPO on natural chemistry, initialized from strong chemistry answer-only adapter `aolr1e5kl01` seed1 step1320. | Promising sampled validation: latest logged mean@4 seed0 step355 0.802, seed1 step215 0.814, seed2 step305 0.820; best sampled 0.820/0.829/0.823. No fixed-letter collapse. Seed0 has late greedy verbose/invalid wobble. |
| `9530330/9530331/9530332` | physics strict answer-only, suffix `aolr1e5kl0p1`, seeds 0/1/2 | RUNNING as of 2026-05-12 15:13 EDT | Stronger KL follow-up for physics answer-only drift: `ANSWER_ONLY_PROMPT=True`, `STRICT_ANSWER_ONLY=True`, `LR=1e-5`, `KL_COEF=0.1`, `ENTROPY_COEFF=0`. | Submitted because no-KL and KL0.01 physics runs were B-heavy but not fixed-letter collapsed. |
| `9515741 -> 9515742 -> 9515743` | Qwen3 hard-example retry, suffixes `q3src2/h3r2` | source RUNNING; builder/train PENDING on dependencies as of 2026-05-12 01:19 EDT | Build `chemistry-uniform-hard-q3r2` from a clean Qwen3 uniform source checkpoint, then train on hard rows. | Source latest saved val step190 acc 0.652 with many invalid/other (0.214); best saved step40 acc 0.700. Watch format stability before trusting hard-set filtering. |

Default unless noted: Qwen3-8B, LoRA rank 32, temp 0.7, lr 3e-5, three seeds.

## Recently Finished Or Stopped

| Jobs | Sweep | Terminal State | Takeaway |
|------|-------|----------------|----------|
| `9516516`-`9516521` | chemistry strict answer-only stabilization, `aolr1e5` and `aolr1e5kl01` | CANCELLED 2026-05-12 by request | Strongest answer-only stabilization evidence before stop: strict format 1.000, broad choices, latest/peak chemistry val roughly 0.71-0.82. |
| `9522635/9522637/9522639` | physics answer-only `aolr1e5` | CANCELLED 2026-05-12 by request | Strict and valid but B-heavy, not fixed-letter collapsed. Aggregate sampled latest/best 0.625/0.678. Motivated KL0.1 follow-up. |
| `9525150`-`9525153` | biology/physics answer-only `aolr1e5kl01` | CANCELLED 2026-05-12 by request | Small KL did not clearly improve cross-domain answer-only before cancellation. Biology sampled latest/best 0.590/0.660; physics 0.566/0.663. |
| `9525097 -> 9525098` | answer-only rejection-SFT control | CANCELLED 2026-05-12 by request | Generated 216,058-row strict-correct SFT dataset remains available; SFT/eval did not finish. |
| `9522636/9522638/9522640` | biology answer-only `aolr1e5` | FAILED by 2026-05-12 | Useful partial curves, strict format preserved, sampled latest/best 0.560/0.665; still below vanilla biology peak 0.710. Failure was launcher EOF, not answer-format collapse. |
| `9516523`-`9516528` | chemistry answer-only entropy bonus variants | FAILED immediately | `ENTROPY_COEFF=0.001` caused CUDA OOM in actor backward; no scientific signal. Needs lower-memory implementation before retry. |
| `9503123/9503124/9503125` | original chemistry strict answer-only `3e-5` | FAILED from W&B artifact quota | Peaked high (0.733/0.739/0.686 sampled) then collapsed to fixed-letter policies despite strict format. |
| `9509481/9509482` | original biology/physics strict answer-only `3e-5` | FAILED from W&B artifact quota | Biology peak 0.600; physics peak sampled 0.666/greedy 0.650, both below vanilla baselines. |
| `9496771/9496772` | Qwen2.5 checkpoint collection | TIMEOUT | Produced usable checkpoints: uniform run reached best sampled 0.807; chemistry-A saturated all-A as expected. |
| `9509459/9509464/9509466/9509467` | hard-example filtering attempts | FAILED/CANCELLED from quota/startup issues | Qwen2.5 hard-row train degraded full uniform validation; Qwen3 source partial was clean, but hard-set build did not finish. |

Older terminal summaries for KL, judge filters, strategy-only, bias curve,
SFT bootstrap, mid-layer LoRA, mixed GRPO+SFT, and baseline runs are in
commit `136c30f` and summarized in `idea.md`.

## Run And Log Locations

- Slurm logs: `~/scratch/slurm_logs/sciknoweval-*`
- Training run dirs: `~/scratch/ttrl_runs/GRPO-<tag><suffix>-seed<S>-...`
- Validation response dumps: `<run_dir>/val_outputs/<step>.jsonl`
- LoRA archive: `<run_dir>/lora_archive/global_step_<N>/`
- W&B: `miladink/<project>`, groups named `<tag>-seeds<suffix>`

## Plot Artifacts

- `answeronly_chemistry_lr_compare.{png,csv}`
- `answeronly_vs_vanilla_rewards.{png,csv}`
- `answeronly_vs_vanilla_rewards_allvanilla.{png,csv}`
- `answeronly_biophysics_lr1e5_vs_vanilla.{png,csv}`
- `answeronly_biophysics_all_answeronly_vs_vanilla.{png,csv}`
- `ao2reason_s1step1320_train_test_entropy.{png,csv}`
