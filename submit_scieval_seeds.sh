#!/bin/bash
# Submit 3-seed SciKnowEval GRPO runs against a baked dataset variant.
#
# Required env: DATASET (e.g. chemistry-A)
# Optional env: VAL_DATASET (default = DATASET), DOMAIN, LR, TEMP, RUN_SUFFIX,
#               TOTAL_EPOCHS, CHOICE_PERMUTATION, SEEDS (default "0 1 2"), MODEL_PATH
#
# Examples:
#   # Train on bio-A (always-correct=A), validate on bio-A:
#   DATASET=biology-A bash submit_scieval_seeds.sh
#
#   # Train on chemistry-A, validate on untouched chemistry:
#   DATASET=chemistry-A VAL_DATASET=chemistry bash submit_scieval_seeds.sh
#
#   # Biology uniform train, original val:
#   DATASET=biology-uniform VAL_DATASET=biology bash submit_scieval_seeds.sh

REPO=/home/mila/a/aghajohm/repos/generalization_slope_different_order
: "${DATASET:?need DATASET (e.g. chemistry-A)}"
VAL_DATASET=${VAL_DATASET:-$DATASET}
SEEDS=${SEEDS:-"0 1 2"}
RUN_SUFFIX=${RUN_SUFFIX:-}

mkdir -p /home/mila/a/aghajohm/scratch/slurm_logs

TAG="${DATASET//-/_}"
if [ "$VAL_DATASET" != "$DATASET" ]; then
    TAG="${TAG}__val_${VAL_DATASET//-/_}"
fi
SUFFIX_PART=""
[ -n "$RUN_SUFFIX" ] && SUFFIX_PART="-$RUN_SUFFIX"

echo "=== SciKnowEval Seeds: train=$DATASET val=$VAL_DATASET suffix=${RUN_SUFFIX:-<none>} ==="

EXPORTS="ALL,DATASET=${DATASET},VAL_DATASET=${VAL_DATASET}"
for VAR in DOMAIN LR TEMP TOTAL_EPOCHS CHOICE_PERMUTATION KL_COEF RUN_SUFFIX MODEL_PATH TRAIN_BATCH_SIZE ROLLOUT_BATCH_SIZE MINI_BATCH_SIZE JUDGE_FILTER JUDGE_MODE JUDGE_THRESHOLD JUDGE_MAX_TOKENS JUDGE_LOG_ONLY LORA_LAYER_RANGE LORA_TARGET_MODULES POS_ADV; do
    if [ -n "${!VAR}" ]; then
        EXPORTS="${EXPORTS},${VAR}=${!VAR}"
    fi
done

for SEED in $SEEDS; do
    sbatch --job-name="sciknoweval-${TAG}${SUFFIX_PART}-seed${SEED}" \
           --export="${EXPORTS},SEED=${SEED}" \
           ${REPO}/slurm_scieval_seed_job.sh
    echo "  Submitted seed ${SEED}"
done

echo ""
echo "Check with: squeue -u \$USER"
echo "Logs:        ~/scratch/slurm_logs/sciknoweval-${TAG}${SUFFIX_PART}-seed*"
echo "Checkpoints: ~/scratch/ttrl_runs/GRPO-${TAG}${SUFFIX_PART}-seed*/"
echo "Val dumps:   ~/scratch/ttrl_runs/GRPO-${TAG}${SUFFIX_PART}-seed*/val_outputs/"
