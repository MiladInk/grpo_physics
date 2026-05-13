#!/bin/bash
# Generate a rejection-filtered SciKnowEval SFT parquet with vLLM.
#
# Example:
#   sbatch --job-name=gen-sft-chem-ao-512k \
#     --export=ALL,DATASET_JSON=ourdatasets/sciknoweval/chemistry/train.json,OUT_DIR=ourdatasets/sciknoweval_sft/chemistry-qwen3-8b-answeronly-base-512k-correct \
#     slurm_generate_sft_sciknoweval_job.sh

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
export VLLM_ALLREDUCE_USE_SYMM_MEM=0
export VLLM_USE_V1=1

DATASET_JSON=${DATASET_JSON:-ourdatasets/sciknoweval/chemistry/train.json}
OUT_DIR=${OUT_DIR:-ourdatasets/sciknoweval_sft/chemistry-qwen3-8b-answeronly-base-512k-correct}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-8B}
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-8B}
PROMPT_MODE=${PROMPT_MODE:-answer_only}
KEEP_POLICY=${KEEP_POLICY:-all_correct}
STRICT_ANSWER_ONLY=${STRICT_ANSWER_ONLY:-True}
TARGET_ROLLOUTS=${TARGET_ROLLOUTS:-512000}
TEMP=${TEMP:-0.7}
TOP_P=${TOP_P:-1.0}
MAX_TOKENS=${MAX_TOKENS:-32}
GENERATION_BATCH_SIZE=${GENERATION_BATCH_SIZE:-32}
GEN_SEED=${GEN_SEED:-0}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.85}
TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-1}

ARGS=(
  --dataset "$DATASET_JSON"
  --model "$MODEL_PATH"
  --base-model "$BASE_MODEL"
  --out "$OUT_DIR"
  --target-rollouts "$TARGET_ROLLOUTS"
  --prompt-mode "$PROMPT_MODE"
  --keep-policy "$KEEP_POLICY"
  --temperature "$TEMP"
  --top-p "$TOP_P"
  --max-tokens "$MAX_TOKENS"
  --generation-batch-size "$GENERATION_BATCH_SIZE"
  --seed "$GEN_SEED"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"
)

if [ "$STRICT_ANSWER_ONLY" = "1" ] || [ "$STRICT_ANSWER_ONLY" = "True" ] || [ "$STRICT_ANSWER_ONLY" = "true" ]; then
  ARGS+=(--strict-answer-only)
fi
if [ -n "${CHECKPOINT:-}" ]; then
  ARGS+=(--checkpoint "$CHECKPOINT")
fi
if [ -n "${ADAPTER:-}" ]; then
  ARGS+=(--adapter "$ADAPTER")
fi
if [ -n "${TOKENIZER:-}" ]; then
  ARGS+=(--tokenizer "$TOKENIZER")
fi
if [ "${ENABLE_THINKING:-False}" = "1" ] || [ "${ENABLE_THINKING:-False}" = "True" ] || [ "${ENABLE_THINKING:-False}" = "true" ]; then
  ARGS+=(--enable-thinking)
fi
if [ -n "${LIMIT:-}" ]; then
  ARGS+=(--limit "$LIMIT")
fi

python data/sft/generate_sft_sciknoweval.py "${ARGS[@]}"
