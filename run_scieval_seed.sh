#!/bin/bash
# Generalized GRPO run script for SciKnowEval datasets — original or baked variants.
#
# Usage: bash run_scieval_seed.sh SEED
# Required env:
#   DATASET       - train dataset dir name under ourdatasets/sciknoweval/
#                   (e.g. biology, chemistry-A, physics-uniform)
# Optional env:
#   VAL_DATASET   - val dataset dir name (default: $DATASET)
#   DOMAIN        - SciKnowEval domain (Biology/Chemistry/Physics/Material).
#                   Required only if DATASET or VAL_DATASET points to an un-baked original dir
#                   whose train/test JSON+parquet still need to be generated.
#   LR, TEMP, MODEL_PATH, TOTAL_EPOCHS, CHOICE_PERMUTATION,
#   TRAIN_BATCH_SIZE, ROLLOUT_BATCH_SIZE, MINI_BATCH_SIZE, RUN_SUFFIX
#
# Per-step validation responses are dumped to ${default_local_dir}/val_outputs/<step>.jsonl.

set -e

SEED=${1:?need SEED (e.g. 0)}
DATASET=${DATASET:?need DATASET (e.g. chemistry-A)}
VAL_DATASET=${VAL_DATASET:-$DATASET}
DOMAIN=${DOMAIN:-}
RUN_SUFFIX=${RUN_SUFFIX:-}
LR=${LR:-3e-5}
TEMP=${TEMP:-0.7}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-32}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-8}
MINI_BATCH_SIZE=${MINI_BATCH_SIZE:-8}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-8B}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-90}
CHOICE_PERMUTATION=${CHOICE_PERMUTATION:-False}
KL_COEF=${KL_COEF:-0}
JUDGE_FILTER=${JUDGE_FILTER:-0}
JUDGE_MODE=${JUDGE_MODE:-threshold}
JUDGE_THRESHOLD=${JUDGE_THRESHOLD:-5}
JUDGE_MAX_TOKENS=${JUDGE_MAX_TOKENS:-512}
JUDGE_LOG_ONLY=${JUDGE_LOG_ONLY:-True}
# Positive-advantage-only GRPO (RAFT-like): clamp negative advantages to 0
# before the policy update. Default off keeps standard GRPO behaviour.
POS_ADV=${POS_ADV:-False}
# LoRA scope: by default LoRA touches all linear modules (PEFT "all-linear").
# To restrict to a contiguous middle band of transformer blocks, set
# LORA_LAYER_RANGE="lo-hi" (inclusive, e.g. "12-23" for Qwen3-8B's 36-layer
# middle third). For full custom control, set LORA_TARGET_MODULES to a regex
# string (PEFT full-match) — overrides LORA_LAYER_RANGE if both are set.
LORA_LAYER_RANGE=${LORA_LAYER_RANGE:-}
LORA_TARGET_MODULES=${LORA_TARGET_MODULES:-}

hydra_quote() {
    # Quote a scalar as a Hydra string literal. This is needed for regex
    # values containing grammar characters like "(" and "|".
    local value="$1"
    value=${value//\'/\'\\\'\'}
    printf "'%s'" "$value"
}

source /home/mila/a/aghajohm/scratch/envs/gs_vllm017/bin/activate

CONFIG_NAME="baseline_grpo"

TRAIN_DATA_PATH="ourdatasets/sciknoweval/${DATASET}"
VAL_DATA_PATH="ourdatasets/sciknoweval/${VAL_DATASET}"

SUFFIX_PART=""
[ -n "$RUN_SUFFIX" ] && SUFFIX_PART="-$RUN_SUFFIX"

TAG="${DATASET//-/_}"
if [ "$VAL_DATASET" != "$DATASET" ]; then
    TAG="${TAG}__val_${VAL_DATASET//-/_}"
fi
EXP_NAME="GRPO-${TAG}${SUFFIX_PART}-seed${SEED}-lr${LR}-temp${TEMP}"

USE_KL_LOSS=False
if awk "BEGIN{exit !(${KL_COEF}+0 > 0)}"; then
    USE_KL_LOSS=True
fi

JUDGE_ENABLE=False
if [ "$JUDGE_FILTER" = "1" ] || [ "$JUDGE_FILTER" = "True" ] || [ "$JUDGE_FILTER" = "true" ]; then
    JUDGE_ENABLE=True
fi
WANDB_GROUP="${TAG}-seeds${SUFFIX_PART}"

# Resolve LoRA target_modules override.
# Result -> $LORA_TARGET_REGEX (empty means "use config default = all-linear").
LORA_TARGET_REGEX=""
if [ -n "$LORA_TARGET_MODULES" ]; then
    LORA_TARGET_REGEX="$LORA_TARGET_MODULES"
elif [ -n "$LORA_LAYER_RANGE" ]; then
    LO=${LORA_LAYER_RANGE%-*}
    HI=${LORA_LAYER_RANGE#*-}
    if ! [[ "$LO" =~ ^[0-9]+$ ]] || ! [[ "$HI" =~ ^[0-9]+$ ]] || [ "$LO" -gt "$HI" ]; then
        echo "[error] LORA_LAYER_RANGE='${LORA_LAYER_RANGE}' must be 'lo-hi' with lo<=hi" >&2
        exit 1
    fi
    ALT=""
    for ((i=LO; i<=HI; i++)); do
        if [ -z "$ALT" ]; then ALT="$i"; else ALT="$ALT|$i"; fi
    done
    # PEFT full-matches target_modules regex against module keys like
    # "model.layers.12.self_attn.q_proj" / "model.layers.12.mlp.down_proj".
    LORA_TARGET_REGEX=".*\\.layers\\.(${ALT})\\..*_proj"
fi

export PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
export PYTHONPATH=$PROJECT_ROOT:$PYTHONPATH
export USER=${USER:-$(whoami)}
export TASK="$TRAIN_DATA_PATH"

unset ROCR_VISIBLE_DEVICES
export WANDB_ENTITY=miladink
export HF_HOME=/home/mila/a/aghajohm/scratch/hf_home
export TORCHINDUCTOR_CACHE_DIR=/home/mila/a/aghajohm/scratch/torchinductor_cache
export TOKENIZERS_PARALLELISM=true
export NCCL_DEBUG=WARN
export VLLM_LOGGING_LEVEL=WARN
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=true
export VLLM_ALLREDUCE_USE_SYMM_MEM=0
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_CUMEM_ENABLE=0
export VLLM_USE_V1=1

prepare_dir() {
    local rel="$1"
    local abs="${PROJECT_ROOT}/${rel}"
    if [ -f "${abs}/.transform_manifest.json" ]; then
        echo "[info] ${rel} is a baked transformed dataset (manifest present); running prepare in manifest-aware mode."
    fi
    local prep_domain="$DOMAIN"
    if [ -z "$prep_domain" ]; then
        # Infer from dir name for original datasets (biology/chemistry/physics/material).
        local base="$(basename "$rel")"
        case "$base" in
            biology|chemistry|physics|material) prep_domain="$base" ;;
            *)
                if [ ! -f "${abs}/.transform_manifest.json" ]; then
                    echo "[error] Cannot infer DOMAIN for ${rel}; pass DOMAIN=Biology|Chemistry|Physics|Material" >&2
                    exit 1
                fi
                prep_domain="Biology"  # unused for baked dirs — manifest branch short-circuits
                ;;
        esac
    fi
    python "$PROJECT_ROOT/scripts/prepare_sciknoweval_choice_data.py" \
        --data_dir "${abs}" \
        --domain "$prep_domain"
}

prepare_dir "$TRAIN_DATA_PATH"
if [ "$VAL_DATA_PATH" != "$TRAIN_DATA_PATH" ]; then
    prepare_dir "$VAL_DATA_PATH"
fi

SCRATCH=/home/mila/a/aghajohm/scratch
DEFAULT_DIR=${SCRATCH}/ttrl_runs/${EXP_NAME}

ARGS="hydra.run.dir=${SCRATCH}/hydra_outputs/${EXP_NAME} \
ray_kwargs.ray_init.num_cpus=6 \
+ray_kwargs.ray_init.include_dashboard=False \
trainer.n_gpus_per_node=1 \
actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
data.train_files=[\"${PROJECT_ROOT}/${TRAIN_DATA_PATH}/train.parquet\"] \
data.val_files=[\"${PROJECT_ROOT}/${VAL_DATA_PATH}/test.parquet\"] \
data.train_batch_size=$TRAIN_BATCH_SIZE \
data.seed=${SEED} \
trainer.total_epochs=${TOTAL_EPOCHS} \
trainer.group_name=${WANDB_GROUP} \
trainer.wandb_tags=[${WANDB_GROUP}] \
trainer.validation_data_dir=${DEFAULT_DIR}/val_outputs \
actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
actor_rollout_ref.rollout.n=$ROLLOUT_BATCH_SIZE \
actor_rollout_ref.actor.optim.lr=${LR} \
actor_rollout_ref.rollout.temperature=${TEMP} \
actor_rollout_ref.actor.ppo_mini_batch_size=$MINI_BATCH_SIZE \
actor_rollout_ref.model.path=$MODEL_PATH \
algorithm.rollout_correction.rollout_is=token \
actor_rollout_ref.rollout.extra_val_kwargs.enabled=True \
actor_rollout_ref.model.lora_rank=32 \
actor_rollout_ref.model.lora_alpha=64 \
actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
actor_rollout_ref.rollout.gpu_memory_utilization=0.75 \
actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
actor_rollout_ref.rollout.layered_summon=True \
actor_rollout_ref.rollout.load_format=safetensors \
actor_rollout_ref.model.use_liger=True \
actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
actor_rollout_ref.actor.use_dynamic_bsz=True \
actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=16384 \
actor_rollout_ref.actor.fsdp_config.forward_prefetch=True \
actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
trainer.val_before_train=False \
actor_rollout_ref.rollout.free_cache_engine=True \
actor_rollout_ref.rollout.choice_permutation=${CHOICE_PERMUTATION} \
actor_rollout_ref.actor.use_kl_loss=${USE_KL_LOSS} \
actor_rollout_ref.actor.kl_loss_coef=${KL_COEF} \
actor_rollout_ref.actor.use_torch_compile=False \
trainer.save_freq=5 \
trainer.max_actor_ckpt_to_keep=1 \
+trainer.lora_archive_freq=${LORA_ARCHIVE_FREQ:-20} \
algorithm.judge_filter.enable=${JUDGE_ENABLE} \
algorithm.judge_filter.mode=${JUDGE_MODE} \
algorithm.judge_filter.threshold=${JUDGE_THRESHOLD} \
algorithm.judge_filter.max_tokens=${JUDGE_MAX_TOKENS} \
algorithm.judge_filter.log_only=${JUDGE_LOG_ONLY} \
algorithm.positive_advantage_only=${POS_ADV} \
trainer.default_local_dir=${DEFAULT_DIR}"

if [ -n "$LORA_TARGET_REGEX" ]; then
    # Hydra parses unquoted regex metacharacters like "(" and "|" as override
    # grammar, so pass the regex as a quoted string literal.
    ARGS="$ARGS actor_rollout_ref.model.target_modules=$(hydra_quote "$LORA_TARGET_REGEX")"
fi

echo "----------------------------------------------------------------"
echo "Experiment: $EXP_NAME"
echo "Train data: $TRAIN_DATA_PATH"
echo "Val data:   $VAL_DATA_PATH"
echo "Val dump:   ${DEFAULT_DIR}/val_outputs/<step>.jsonl"
echo "LR: $LR | Temperature: $TEMP | Seed: $SEED | Epochs: $TOTAL_EPOCHS"
echo "choice_permutation: $CHOICE_PERMUTATION"
echo "use_kl_loss: $USE_KL_LOSS | kl_loss_coef: $KL_COEF"
echo "judge_filter: enable=$JUDGE_ENABLE mode=$JUDGE_MODE threshold=$JUDGE_THRESHOLD log_only=$JUDGE_LOG_ONLY"
echo "positive_advantage_only: $POS_ADV"
echo "lora_target_modules: ${LORA_TARGET_REGEX:-<default: all-linear>}"
echo "W&B group: $WANDB_GROUP"
echo "----------------------------------------------------------------"

bash "$PROJECT_ROOT/training/verl_training.sh" "$EXP_NAME" "$CONFIG_NAME" "$TRAIN_DATA_PATH" $ARGS \
    "actor_rollout_ref.actor.optim.override_optimizer_config={fused: true}"
