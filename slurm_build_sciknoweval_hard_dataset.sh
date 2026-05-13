#!/bin/bash
#SBATCH --partition=long
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=6
#SBATCH --mem=48G --gres=gpu:a100l:1 --time=12:00:00
#SBATCH --output=/home/mila/a/aghajohm/scratch/slurm_logs/%x-%j.out
#SBATCH --error=/home/mila/a/aghajohm/scratch/slurm_logs/%x-%j.err

set -euo pipefail

cd /home/mila/a/aghajohm/repos/generalization_slope_different_order
source /home/mila/a/aghajohm/scratch/envs/gs_vllm017/bin/activate

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export HF_HOME=/home/mila/a/aghajohm/scratch/hf_home
export TORCHINDUCTOR_CACHE_DIR=/home/mila/a/aghajohm/scratch/torchinductor_cache
export TOKENIZERS_PARALLELISM=true
export VLLM_LOGGING_LEVEL=WARN
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=true
export VLLM_ALLREDUCE_USE_SYMM_MEM=0
export VLLM_USE_V1=1

ARGS=(
  --source-dataset "${SOURCE_DATASET:-chemistry-uniform}"
  --output-dataset "${OUTPUT_DATASET:-chemistry-uniform-hard}"
  --run-dir "${SOURCE_RUN_DIR:-/home/mila/a/aghajohm/scratch/ttrl_runs/GRPO-chemistry_uniform-qwen2p5_7b_ckpt-seed0-lr3e-5-temp0.7}"
  --base-model "${BASE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
  --temperature "${TEMP:-0.7}"
  --top-p "${TOP_P:-1.0}"
  --max-tokens "${MAX_TOKENS:-8192}"
  --seed "${FILTER_SEED:-0}"
  --batch-size "${FILTER_BATCH_SIZE:-64}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.85}"
  --overwrite
)

if [ -n "${CHECKPOINT_STEP:-}" ]; then
  ARGS+=(--checkpoint-step "$CHECKPOINT_STEP")
fi

if [ -n "${FILTER_LIMIT:-}" ]; then
  ARGS+=(--limit "$FILTER_LIMIT")
fi

if [ "${ENABLE_THINKING:-False}" = "True" ] || [ "${ENABLE_THINKING:-False}" = "true" ] || [ "${ENABLE_THINKING:-False}" = "1" ]; then
  ARGS+=(--enable-thinking)
fi

python scripts/build_sciknoweval_hard_dataset.py "${ARGS[@]}"
