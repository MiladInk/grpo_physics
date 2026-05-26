#!/usr/bin/env bash
set -euo pipefail

cd /home/mila/a/aghajohm/repos/generalization_slope_different_order

exec /home/mila/a/aghajohm/scratch/envs/gs_vllm017/bin/python scripts/sft_logprob_tui.py \
  --checkpoint base=base \
  --checkpoint allA=/home/mila/a/aghajohm/scratch/ttrl_runs/GRPO-chemistry_A__val_chemistry-seed0-lr3e-5-temp0.7/lora_archive/global_step_1740 \
  --checkpoint judgefilter=/home/mila/a/aghajohm/scratch/ttrl_runs/GRPO-chemistry_A__val_chemistry-judgefilter_t5-seed0-lr3e-5-temp0.7/lora_archive/global_step_500 \
  --checkpoint vanilla=/home/mila/a/aghajohm/scratch/ttrl_runs/GRPO-chemistry-baseline-fix1-seed1-lr3e-5-temp0.7/lora_archive/global_step_125 \
  --checkpoint difforder=/home/mila/a/aghajohm/scratch/ttrl_runs/GRPO-chemistry-difforder-fix1-seed1-lr3e-5-temp0.7/lora_archive/global_step_135 \
  --base-model Qwen/Qwen3-8B \
  --sft-data chem_sft=ourdatasets/sciknoweval_sft/chemistry-qwen3-8b-n8-t0p7-v1/train.parquet \
  --source-data chem_test=ourdatasets/sciknoweval/chemistry/test.json \
  --max-model-len 8192 \
  --gen-max-tokens 2048
