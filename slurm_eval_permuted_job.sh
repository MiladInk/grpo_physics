#!/bin/bash
#SBATCH --partition=main
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=2
#SBATCH --mem=48G --gres=gpu:a100l:1 --time=12:00:00
#SBATCH --output=/home/mila/a/aghajohm/scratch/slurm_logs/%x-%j.out
#SBATCH --error=/home/mila/a/aghajohm/scratch/slurm_logs/%x-%j.err

# Variables expected from --export:
#   RUN_DIR   — full path to ttrl_runs/<run_name>
#   DATASET   — biology | physics | chemistry | material

REPO=/home/mila/a/aghajohm/repos/generalization_slope_different_order
OUTPUT_DIR=/home/mila/a/aghajohm/scratch/eval_permuted

source /home/mila/a/aghajohm/scratch/envs/gs_vllm017/bin/activate

export HF_HOME=/home/mila/a/aghajohm/scratch/hf_home
export VLLM_LOGGING_LEVEL=WARN
export TOKENIZERS_PARALLELISM=true

echo "=== eval_checkpoint_permuted ==="
echo "RUN_DIR:  $RUN_DIR"
echo "DATASET:  $DATASET"
echo "OUTPUT:   $OUTPUT_DIR"
echo "================================"

python "$REPO/scripts/eval_checkpoint_permuted.py" \
    --run_dir   "$RUN_DIR" \
    --dataset   "$DATASET" \
    --data_root "$REPO" \
    --output_dir "$OUTPUT_DIR" \
    --n_train 200 \
    --n_test  200 \
    --n_samples 4 \
    --seed 0
