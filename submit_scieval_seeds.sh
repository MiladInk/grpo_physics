#!/bin/bash
# Submit 3-seed SciKnowEval GRPO runs against a baked dataset variant.
#
# Required env: DATASET (e.g. chemistry-A)
# Optional env: VAL_DATASET (default = DATASET), DOMAIN, LR, TEMP, RUN_SUFFIX,
#               TOTAL_EPOCHS, CHOICE_PERMUTATION, CHOICE_PERMUTATION_MODE,
#               CHOICE_LABEL_MODE, ANSWER_ONLY_PROMPT, STRICT_ANSWER_ONLY,
#               ENTROPY_COEFF, SEEDS (default "0 1 2"), MODEL_PATH,
#               LORA_ADAPTER_PATH, SCIEVAL_ENV_PATH, QWEN35_ENV_PATH,
#               QWEN35_USE_FRESH_ENV, QWEN35_USE_TRANSFORMERS_OVERLAY,
#               QWEN35_ATTN_IMPLEMENTATION, USE_REMOVE_PADDING, SBATCH_MEM,
#               SBATCH_TIME, SBATCH_PARTITION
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
SBATCH_PARTITION=${SBATCH_PARTITION:-long}
SBATCH_MEM=${SBATCH_MEM:-48G}
SBATCH_TIME=${SBATCH_TIME:-48:00:00}
SBATCH_CPUS_PER_TASK=${SBATCH_CPUS_PER_TASK:-6}
SBATCH_GRES=${SBATCH_GRES:-gpu:a100l:1}

mkdir -p /home/mila/a/aghajohm/scratch/slurm_logs

TAG="${DATASET//-/_}"
if [ "$VAL_DATASET" != "$DATASET" ]; then
    TAG="${TAG}__val_${VAL_DATASET//-/_}"
fi
SUFFIX_PART=""
[ -n "$RUN_SUFFIX" ] && SUFFIX_PART="-$RUN_SUFFIX"

echo "=== SciKnowEval Seeds: train=$DATASET val=$VAL_DATASET suffix=${RUN_SUFFIX:-<none>} ==="
echo "=== Slurm: partition=$SBATCH_PARTITION mem=$SBATCH_MEM time=$SBATCH_TIME cpus=$SBATCH_CPUS_PER_TASK gres=$SBATCH_GRES ==="

EXPORTS="ALL,DATASET=${DATASET},VAL_DATASET=${VAL_DATASET}"
for VAR in DOMAIN LR TEMP TOTAL_EPOCHS CHOICE_PERMUTATION CHOICE_PERMUTATION_MODE CHOICE_LABEL_MODE KL_COEF ENTROPY_COEFF RUN_SUFFIX MODEL_PATH LORA_ADAPTER_PATH SCIEVAL_ENV_PATH QWEN35_ENV_PATH QWEN35_USE_FRESH_ENV QWEN35_TRANSFORMERS_PATH QWEN35_USE_TRANSFORMERS_OVERLAY QWEN35_ATTN_IMPLEMENTATION USE_REMOVE_PADDING TRAIN_BATCH_SIZE ROLLOUT_BATCH_SIZE MINI_BATCH_SIZE JUDGE_FILTER JUDGE_OBJECTIVE JUDGE_MODE JUDGE_THRESHOLD JUDGE_MAX_TOKENS JUDGE_LOG_ONLY VLLM_ENFORCE_EAGER LORA_LAYER_RANGE LORA_TARGET_MODULES QWEN35_DEFAULT_LORA_TARGET_MODULES POS_ADV SFT_MIX SFT_MIX_DATA_DIR SFT_MIX_COEF SFT_MIX_BATCH_SIZE SFT_MIX_MAX_LENGTH STRATEGY_PROMPT STRATEGY_PROMPT_MODE STRATEGY_PROMPT_TRAIN_ONLY STRATEGY_LOSS_PROMPT_MODE ANSWER_ONLY_PROMPT INOCULATION_PROMPT STRICT_ANSWER_ONLY STRATEGY_TOKEN_WEIGHTING STRATEGY_WEIGHT EXECUTE_WEIGHT GIBBERISH_WEIGHT ANSWER_WEIGHT OUTSIDE_WEIGHT STRATEGY_INCLUDE_TAGS STRATEGY_MISSING_POLICY STRATEGY_REQUIRED_TAG; do
    if [ -n "${!VAR}" ]; then
        EXPORTS="${EXPORTS},${VAR}=${!VAR}"
    fi
done

for SEED in $SEEDS; do
    sbatch --job-name="sciknoweval-${TAG}${SUFFIX_PART}-seed${SEED}" \
           --partition="$SBATCH_PARTITION" \
           --cpus-per-task="$SBATCH_CPUS_PER_TASK" \
           --mem="$SBATCH_MEM" \
           --gres="$SBATCH_GRES" \
           --time="$SBATCH_TIME" \
           --export="${EXPORTS},SEED=${SEED}" \
           ${REPO}/slurm_scieval_seed_job.sh
    echo "  Submitted seed ${SEED}"
done

echo ""
echo "Check with: squeue -u \$USER"
echo "Logs:        ~/scratch/slurm_logs/sciknoweval-${TAG}${SUFFIX_PART}-seed*"
echo "Checkpoints: ~/scratch/ttrl_runs/GRPO-${TAG}${SUFFIX_PART}-seed*/"
echo "Val dumps:   ~/scratch/ttrl_runs/GRPO-${TAG}${SUFFIX_PART}-seed*/val_outputs/"
