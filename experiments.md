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

Last refreshed from logs/queue: 2026-05-12 21:34 EDT.

| Jobs | Sweep | State | What It Tests | Latest Takeaway |
|------|-------|-------|---------------|-----------------|
| `9530793/9530794/9530795` | physics answer-only-to-reasoning warm start, suffix `ao2reason_aolr1e5s0step820`, seeds 0/1/2 | RUNNING as of 2026-05-12 21:34 EDT | Normal reasoning GRPO on natural physics, initialized from the best local physics answer-only adapter (`GRPO-physics-aolr1e5-seed0-lr1e-5-temp0.7/lora_archive/global_step_820`). | First saved validation dumps are in: seed0/1/2 latest steps 50/55/65 have acc 0.675/0.662/0.688, invalid 0.062/0.025/0.062, and B-heavy choices (B about 0.40-0.45). Outputs are already long (median ~1.6k chars), so watch for the same length/format drift seen in other reasoning runs. |
| `9523838/9523839/9523840` | chemistry answer-only-to-reasoning warm start, suffix `ao2reason_s1step1320`, seeds 0/1/2 | RUNNING as of 2026-05-12 21:34 EDT | Normal reasoning GRPO on natural chemistry, initialized from strong chemistry answer-only adapter `aolr1e5kl01` seed1 step1320. | Still the healthiest active sweep. Latest saved dumps: seed0 step510 acc 0.794 with broad valid choices, seed1 step315 acc 0.710 with invalid 0.176, seed2 step440 acc 0.808 with broad valid choices. Seed1 still has a format/invalid wobble, but seeds 0/2 remain strong and non-collapsed. |
| `9530330/9530331/9530332` | physics strict answer-only, suffix `aolr1e5kl0p1`, seeds 0/1/2 | RUNNING as of 2026-05-12 21:34 EDT | Stronger KL follow-up for physics answer-only drift: `ANSWER_ONLY_PROMPT=True`, `STRICT_ANSWER_ONLY=True`, `LR=1e-5`, `KL_COEF=0.1`, `ENTROPY_COEFF=0`. | All three are now running again. Latest saved dumps at steps 325/360/435 have acc 0.525/0.562/0.550, strict format 1.000, invalid 0.000, and persistent B-heavy predictions (B about 0.46-0.53). KL=0.1 has not fixed the physics answer-only drift so far. |
| `9515741 -> 9515742 -> 9515743` | Qwen3 hard-example retry, suffixes `q3src2/h3r2` | source RUNNING; builder/train PENDING on dependencies as of 2026-05-12 21:34 EDT | Build `chemistry-uniform-hard-q3r2` from a clean Qwen3 uniform source checkpoint, then train on hard rows. | Source is still not clean and appears to be worsening. Latest saved dump step320 has acc 0.581, invalid 0.333, broad valid-letter counts among parseable answers, and extreme length instability (median ~1.5k chars, p75 ~33.7k). Builder/train remain blocked on this source dependency. |

Default unless noted: Qwen3-8B, LoRA rank 32, temp 0.7, lr 3e-5, three seeds.

## Recently Finished Or Stopped

| Jobs | Sweep | Terminal State | Takeaway |
|------|-------|----------------|----------|
| local `cn-g019` | chemistry answer-only rejection-SFT, suffix `ao512k_sft1epoch_4gpu_packed_b512_nogc_tok8192` | COMPLETED 2026-05-12 | Local 4-GPU verl SFT finished one epoch over 216,058 strict-correct answer-only rows in 421 steps / ~60 min with no padding, dynamic token batching, remove-padding, Liger, LoRA rank 32, full FSDP, no gradient checkpointing, global batch 512, LR `1e-4`. Final loss was `1.52e-5` after a rapid `6.94 -> <0.01` drop. Chemistry answer-only test eval at `global_step_421` used all 210 `chemistry/test.json` rows, 4 samples/question, `max_tokens=32`: original sample/majority `0.707/0.700`, permuted `0.696/0.695`, strict answer-only format `840/840` on both original and permuted. Data coverage check 2026-05-12: rows are strict answer-only tags, not visible reasoning trajectories; 1,336/1,890 train questions had at least one accepted correct completion and 554 had none. Checkpoint audit 2026-05-12: only final `global_step_421` was saved/evaluated, so an intermediate SFT early-stopping peak is not ruled out by this run. Outputs live under `~/scratch/eval_permuted_sft_local/SFT-chemistry_qwen3_8b_answeronly_base_512k_correct-ao512k_sft1epoch_4gpu_packed_b512_nogc_tok8192-seed0-lr1e-4/`. |
| local eval | Qwen2.5 full-uniform plus hard-only LoRA merge | COMPLETED 2026-05-12 | `scripts/eval_qwen2p5_hard_merge.py` evaluated full-uniform step740, hard-only step140, and exact LoRA-delta merges on all 210 `chemistry-uniform` test rows with 4 samples/question. Endpoints: full 0.785/0.790/0.819 sample/majority/pass@4; hard 0.392/0.410/0.614. Hard-weight sweep 0.10/0.25/0.50/0.75/0.90 gave sample acc 0.795/0.776/0.763/0.610/0.471 and majority 0.800/0.776/0.781/0.638/0.471, invalid 0.000. A small hard-only admixture may help slightly, but larger weights quickly degrade. Outputs live under `~/scratch/eval_merges/qwen2p5_uniform_step740_hard_step140_equal_lora/` and `~/scratch/eval_merges/qwen2p5_uniform_step740_hard_step140_weight_sweep/`. |
| `9516516`-`9516521` | chemistry strict answer-only stabilization, `aolr1e5` and `aolr1e5kl01` | CANCELLED 2026-05-12 by request | Strongest answer-only stabilization evidence before stop: strict format 1.000, broad choices, latest/peak chemistry val roughly 0.71-0.82. |
| `9531108 -> 9531132; 9531294 -> 9531296; 9531301 -> 9531303` | superseded answer-only rejection-SFT submissions | CANCELLED/FAILED 2026-05-12 | `9531108` used padded `fsdp_sft_trainer`; observed steps were ~245-249s because it padded ~303-token examples to `MAX_LENGTH=4096`, so it was cancelled along with eval `9531132`. First packed wrapper `9531294` failed immediately with `source: not found` before training; eval dependency `9531296` was cancelled. Packed retry `9531301` and eval `9531303` were cancelled before starting because the run will be relaunched later in a 4-GPU environment. |
| `9522635/9522637/9522639` | physics answer-only `aolr1e5` | CANCELLED 2026-05-12 by request | Strict and valid but B-heavy, not fixed-letter collapsed. Aggregate sampled latest/best 0.625/0.678. Motivated KL0.1 follow-up. |
| `9525150`-`9525153` | biology/physics answer-only `aolr1e5kl01` | CANCELLED 2026-05-12 by request | Small KL did not clearly improve cross-domain answer-only before cancellation. Biology sampled latest/best 0.590/0.660; physics 0.566/0.663. |
| `9524013; 9524014; 9525097 -> 9525098` | answer-only rejection-SFT control | data gen COMPLETED; SFT/eval CANCELLED 2026-05-12 by request | Generated 216,058 strict-correct answer-only rows from 512k base Qwen3 chemistry samples (42.2% accepted, strict format 1.0). First SFT run stopped at step34 with no checkpoint; retry reached step167 with latest saved checkpoint step160, but LR was effectively near zero because warmup used the 842,999,157-step epoch cap, so loss stayed flat around 6.9. Dependent eval `9525098` never started. |
| `9522636/9522638/9522640` | biology answer-only `aolr1e5` | FAILED by 2026-05-12 | Useful partial curves, strict format preserved, sampled latest/best 0.560/0.665; still below vanilla biology peak 0.710. Failure was launcher EOF, not answer-format collapse. |
| `9516523`-`9516528` | chemistry answer-only entropy bonus variants | FAILED immediately | `ENTROPY_COEFF=0.001` caused CUDA OOM in actor backward; no scientific signal. Needs lower-memory implementation before retry. |
| `9503123/9503124/9503125` | original chemistry strict answer-only `3e-5` | FAILED from W&B artifact quota | Peaked high (0.733/0.739/0.686 sampled) then collapsed to fixed-letter policies despite strict format. |
| `9509481/9509482` | original biology/physics strict answer-only `3e-5` | FAILED from W&B artifact quota | Biology peak 0.600; physics peak sampled 0.666/greedy 0.650, both below vanilla baselines. |
| `9496771/9496772` | Qwen2.5 checkpoint collection | TIMEOUT | Produced usable checkpoints: uniform run reached best sampled 0.807; chemistry-A saturated all-A as expected. |
| `9502979/9502981/9509459/9515740; 9509464/9509466/9509467` | hard-example filtering attempts | FAILED/CANCELLED from quota/startup issues | Qwen2.5 hard set built cleanly from source step300: 382/1890 rows kept (20.2%). First train `9502981` failed before training from W&B tag length. Main hard-only train `9509459` ran to step205 then failed from W&B/disk staging; best sampled full-uniform val was step145 mean@4 0.396 (best@4 0.551), latest logged step200 mean@4 0.383, greedy 0.357. Retry `9515740` was killed at step14 after only step5/10 dumps (latest step10 acc 0.319). Overall Qwen2.5 hard-only degraded sharply versus the source uniform run (best sampled 0.807). Qwen3 source partial was clean, but hard-set build did not finish. |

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
