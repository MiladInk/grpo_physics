#!/bin/bash
#SBATCH --partition=main
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=2
#SBATCH --mem=48G --gres=gpu:a100l:1 --time=12:00:00
#SBATCH --output=/home/mila/a/aghajohm/scratch/slurm_logs/%x-%j.out
#SBATCH --error=/home/mila/a/aghajohm/scratch/slurm_logs/%x-%j.err

# Variables expected from --export:
#   RUN_DIR   — full path to ttrl_runs/<run_name>
#   DATASET   — biology | physics | chemistry | material
# Optional:
#   PROMPT_MODE — reasoning_tags | answer_only
#   MAX_TOKENS, N_TRAIN, N_TEST, N_SAMPLES, OUTPUT_DIR, ALL_CHECKPOINTS

REPO=/home/mila/a/aghajohm/repos/generalization_slope_different_order
OUTPUT_DIR=${OUTPUT_DIR:-/home/mila/a/aghajohm/scratch/eval_permuted}
PROMPT_MODE=${PROMPT_MODE:-reasoning_tags}
MAX_TOKENS=${MAX_TOKENS:-8192}
N_TRAIN=${N_TRAIN:-200}
N_TEST=${N_TEST:-200}
N_SAMPLES=${N_SAMPLES:-4}
ALL_CHECKPOINTS=${ALL_CHECKPOINTS:-False}

EXTRA_ARGS=()
if [[ "$ALL_CHECKPOINTS" == "True" || "$ALL_CHECKPOINTS" == "true" || "$ALL_CHECKPOINTS" == "1" ]]; then
    EXTRA_ARGS+=(--all_checkpoints)
fi

source /home/mila/a/aghajohm/scratch/envs/gs_vllm017/bin/activate

export HF_HOME=/home/mila/a/aghajohm/scratch/hf_home
export VLLM_LOGGING_LEVEL=WARN
export TOKENIZERS_PARALLELISM=true

echo "=== eval_checkpoint_permuted ==="
echo "RUN_DIR:  $RUN_DIR"
echo "DATASET:  $DATASET"
echo "OUTPUT:   $OUTPUT_DIR"
echo "PROMPT:   $PROMPT_MODE"
echo "TOKENS:   $MAX_TOKENS"
echo "ALL CKPT: $ALL_CHECKPOINTS"
echo "================================"

python "$REPO/scripts/eval_checkpoint_permuted.py" \
    --run_dir   "$RUN_DIR" \
    --dataset   "$DATASET" \
    --data_root "$REPO" \
    --output_dir "$OUTPUT_DIR" \
    --n_train "$N_TRAIN" \
    --n_test  "$N_TEST" \
    --n_samples "$N_SAMPLES" \
    --max_tokens "$MAX_TOKENS" \
    --prompt_mode "$PROMPT_MODE" \
    --seed 0 \
    "${EXTRA_ARGS[@]}"
