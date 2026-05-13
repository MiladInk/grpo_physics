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
#   LR, TEMP, MODEL_PATH, LORA_ADAPTER_PATH, TOTAL_EPOCHS, CHOICE_PERMUTATION,
#   CHOICE_PERMUTATION_MODE, CHOICE_LABEL_MODE, ANSWER_ONLY_PROMPT,
#   STRICT_ANSWER_ONLY, ENTROPY_COEFF,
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
LORA_ADAPTER_PATH=${LORA_ADAPTER_PATH:-}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-90}
CHOICE_PERMUTATION=${CHOICE_PERMUTATION:-False}
CHOICE_PERMUTATION_MODE=${CHOICE_PERMUTATION_MODE:-within_group}
CHOICE_LABEL_MODE=${CHOICE_LABEL_MODE:-canonical}
KL_COEF=${KL_COEF:-0}
ENTROPY_COEFF=${ENTROPY_COEFF:-0}
JUDGE_FILTER=${JUDGE_FILTER:-0}
JUDGE_OBJECTIVE=${JUDGE_OBJECTIVE:-reasoning_quality}
JUDGE_MODE=${JUDGE_MODE:-threshold}
JUDGE_THRESHOLD=${JUDGE_THRESHOLD:-5}
JUDGE_MAX_TOKENS=${JUDGE_MAX_TOKENS:-512}
JUDGE_LOG_ONLY=${JUDGE_LOG_ONLY:-True}
# Positive-advantage-only GRPO (RAFT-like): clamp negative advantages to 0
# before the policy update. Default off keeps standard GRPO behaviour.
POS_ADV=${POS_ADV:-False}
# Mix a supervised CE loss into each actor update:
#   SFT_MIX=True
#   SFT_MIX_DATA_DIR=<dir under ourdatasets/sciknoweval_sft/>
#   SFT_MIX_COEF=0.5
SFT_MIX=${SFT_MIX:-False}
SFT_MIX_DATA_DIR=${SFT_MIX_DATA_DIR:-}
SFT_MIX_COEF=${SFT_MIX_COEF:-0}
SFT_MIX_BATCH_SIZE=${SFT_MIX_BATCH_SIZE:-}
SFT_MIX_MAX_LENGTH=${SFT_MIX_MAX_LENGTH:-4096}
# Strategy/execution prompt plus training-only policy-gradient token weights.
# Defaults keep the standard prompt and full-response GRPO loss unchanged.
STRATEGY_PROMPT=${STRATEGY_PROMPT:-False}
STRATEGY_PROMPT_MODE=${STRATEGY_PROMPT_MODE:-strategy_execute}
ANSWER_ONLY_PROMPT=${ANSWER_ONLY_PROMPT:-False}
STRICT_ANSWER_ONLY=${STRICT_ANSWER_ONLY:-False}
STRATEGY_TOKEN_WEIGHTING=${STRATEGY_TOKEN_WEIGHTING:-False}
STRATEGY_WEIGHT=${STRATEGY_WEIGHT:-1.0}
EXECUTE_WEIGHT=${EXECUTE_WEIGHT:-0.0}
GIBBERISH_WEIGHT=${GIBBERISH_WEIGHT:-0.0}
ANSWER_WEIGHT=${ANSWER_WEIGHT:-0.0}
OUTSIDE_WEIGHT=${OUTSIDE_WEIGHT:-0.0}
STRATEGY_INCLUDE_TAGS=${STRATEGY_INCLUDE_TAGS:-False}
STRATEGY_MISSING_POLICY=${STRATEGY_MISSING_POLICY:-zero}
STRATEGY_REQUIRED_TAG=${STRATEGY_REQUIRED_TAG:-strategy}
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

export PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

CONFIG_NAME="baseline_grpo"

TRAIN_DATA_PATH="ourdatasets/sciknoweval/${DATASET}"
VAL_DATA_PATH="ourdatasets/sciknoweval/${VAL_DATASET}"
SFT_MIX_TRAIN_FILE=""
if [ "$SFT_MIX" = "1" ] || [ "$SFT_MIX" = "True" ] || [ "$SFT_MIX" = "true" ]; then
    if [ -z "$SFT_MIX_DATA_DIR" ]; then
        echo "[error] SFT_MIX enabled but SFT_MIX_DATA_DIR is empty" >&2
        exit 1
    fi
    SFT_MIX_TRAIN_FILE="${PROJECT_ROOT}/ourdatasets/sciknoweval_sft/${SFT_MIX_DATA_DIR}/train.parquet"
    if [ ! -f "$SFT_MIX_TRAIN_FILE" ]; then
        echo "[error] SFT mix train file not found: $SFT_MIX_TRAIN_FILE" >&2
        exit 1
    fi
fi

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

PROMPT_ENABLE=$STRATEGY_PROMPT
PROMPT_MODE=$STRATEGY_PROMPT_MODE
if [ "$ANSWER_ONLY_PROMPT" = "1" ] || [ "$ANSWER_ONLY_PROMPT" = "True" ] || [ "$ANSWER_ONLY_PROMPT" = "true" ]; then
    PROMPT_ENABLE=True
    PROMPT_MODE=answer_only
fi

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

if [ -n "$LORA_ADAPTER_PATH" ]; then
    if [ ! -f "${LORA_ADAPTER_PATH}/adapter_config.json" ] || [ ! -f "${LORA_ADAPTER_PATH}/adapter_model.safetensors" ]; then
        echo "[error] LORA_ADAPTER_PATH must point to a PEFT LoRA adapter directory with adapter_config.json and adapter_model.safetensors: ${LORA_ADAPTER_PATH}" >&2
        exit 1
    fi
fi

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
actor_rollout_ref.rollout.choice_permutation_mode=${CHOICE_PERMUTATION_MODE} \
actor_rollout_ref.rollout.choice_label_mode=${CHOICE_LABEL_MODE} \
actor_rollout_ref.actor.use_kl_loss=${USE_KL_LOSS} \
actor_rollout_ref.actor.kl_loss_coef=${KL_COEF} \
actor_rollout_ref.actor.entropy_coeff=${ENTROPY_COEFF} \
actor_rollout_ref.actor.use_torch_compile=False \
trainer.save_freq=5 \
trainer.max_actor_ckpt_to_keep=1 \
+trainer.lora_archive_freq=${LORA_ARCHIVE_FREQ:-20} \
algorithm.judge_filter.enable=${JUDGE_ENABLE} \
algorithm.judge_filter.objective=${JUDGE_OBJECTIVE} \
algorithm.judge_filter.mode=${JUDGE_MODE} \
algorithm.judge_filter.threshold=${JUDGE_THRESHOLD} \
algorithm.judge_filter.max_tokens=${JUDGE_MAX_TOKENS} \
algorithm.judge_filter.log_only=${JUDGE_LOG_ONLY} \
algorithm.positive_advantage_only=${POS_ADV} \
algorithm.sft_mix.enable=${SFT_MIX} \
algorithm.sft_mix.loss_coef=${SFT_MIX_COEF} \
algorithm.sft_mix.max_length=${SFT_MIX_MAX_LENGTH} \
algorithm.strategy_prompt_enable=${PROMPT_ENABLE} \
algorithm.strategy_prompt_mode=${PROMPT_MODE} \
algorithm.strategy_token_weighting.enable=${STRATEGY_TOKEN_WEIGHTING} \
algorithm.strategy_token_weighting.strategy_weight=${STRATEGY_WEIGHT} \
algorithm.strategy_token_weighting.execute_weight=${EXECUTE_WEIGHT} \
algorithm.strategy_token_weighting.gibberish_weight=${GIBBERISH_WEIGHT} \
algorithm.strategy_token_weighting.answer_weight=${ANSWER_WEIGHT} \
algorithm.strategy_token_weighting.outside_weight=${OUTSIDE_WEIGHT} \
algorithm.strategy_token_weighting.include_tags=${STRATEGY_INCLUDE_TAGS} \
algorithm.strategy_token_weighting.missing_strategy_policy=${STRATEGY_MISSING_POLICY} \
algorithm.strategy_token_weighting.required_tag=${STRATEGY_REQUIRED_TAG} \
custom_reward_function.reward_kwargs.strict_answer_only=${STRICT_ANSWER_ONLY} \
trainer.default_local_dir=${DEFAULT_DIR}"

if [ -n "$SFT_MIX_TRAIN_FILE" ]; then
    ARGS="$ARGS algorithm.sft_mix.train_files=[\"${SFT_MIX_TRAIN_FILE}\"]"
fi

if [ -n "$SFT_MIX_BATCH_SIZE" ]; then
    ARGS="$ARGS algorithm.sft_mix.batch_size=${SFT_MIX_BATCH_SIZE}"
fi

if [ -n "$LORA_TARGET_REGEX" ]; then
    # Hydra parses unquoted regex metacharacters like "(" and "|" as override
    # grammar, so pass the regex as a quoted string literal.
    ARGS="$ARGS actor_rollout_ref.model.target_modules=$(hydra_quote "$LORA_TARGET_REGEX")"
fi

if [ -n "$LORA_ADAPTER_PATH" ]; then
    ARGS="$ARGS actor_rollout_ref.model.lora_adapter_path=$(hydra_quote "$LORA_ADAPTER_PATH")"
fi

echo "----------------------------------------------------------------"
echo "Experiment: $EXP_NAME"
echo "Train data: $TRAIN_DATA_PATH"
echo "Val data:   $VAL_DATA_PATH"
echo "Val dump:   ${DEFAULT_DIR}/val_outputs/<step>.jsonl"
echo "LR: $LR | Temperature: $TEMP | Seed: $SEED | Epochs: $TOTAL_EPOCHS"
echo "choice_permutation: $CHOICE_PERMUTATION mode=$CHOICE_PERMUTATION_MODE label_mode=$CHOICE_LABEL_MODE"
echo "use_kl_loss: $USE_KL_LOSS | kl_loss_coef: $KL_COEF | entropy_coeff: $ENTROPY_COEFF"
echo "judge_filter: enable=$JUDGE_ENABLE objective=$JUDGE_OBJECTIVE mode=$JUDGE_MODE threshold=$JUDGE_THRESHOLD log_only=$JUDGE_LOG_ONLY"
echo "positive_advantage_only: $POS_ADV"
echo "sft_mix: enable=$SFT_MIX coef=$SFT_MIX_COEF data=${SFT_MIX_DATA_DIR:-<none>} batch=${SFT_MIX_BATCH_SIZE:-<auto>} max_length=$SFT_MIX_MAX_LENGTH"
echo "strategy_prompt: $PROMPT_ENABLE mode=$PROMPT_MODE (answer_only_prompt=$ANSWER_ONLY_PROMPT)"
echo "strict_answer_only_reward: $STRICT_ANSWER_ONLY"
echo "strategy_token_weighting: enable=$STRATEGY_TOKEN_WEIGHTING strategy=$STRATEGY_WEIGHT execute=$EXECUTE_WEIGHT gibberish=$GIBBERISH_WEIGHT answer=$ANSWER_WEIGHT outside=$OUTSIDE_WEIGHT include_tags=$STRATEGY_INCLUDE_TAGS missing=$STRATEGY_MISSING_POLICY required=$STRATEGY_REQUIRED_TAG"
echo "lora_adapter_path: ${LORA_ADAPTER_PATH:-<none>}"
echo "lora_target_modules: ${LORA_TARGET_REGEX:-<default: all-linear>}"
echo "W&B group: $WANDB_GROUP"
echo "----------------------------------------------------------------"

bash "$PROJECT_ROOT/training/verl_training.sh" "$EXP_NAME" "$CONFIG_NAME" "$TRAIN_DATA_PATH" $ARGS \
    "actor_rollout_ref.actor.optim.override_optimizer_config={fused: true}"
