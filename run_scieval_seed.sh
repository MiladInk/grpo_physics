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
#   LR, TEMP, MODEL_PATH, LORA_ADAPTER_PATH, TOTAL_EPOCHS, SCIEVAL_ENV_PATH,
#   QWEN35_ENV_PATH, QWEN35_USE_FRESH_ENV, QWEN35_USE_TRANSFORMERS_OVERLAY,
#   QWEN35_ATTN_IMPLEMENTATION,
#   CHOICE_PERMUTATION, CHOICE_PERMUTATION_MODE, CHOICE_LABEL_MODE,
#   ANSWER_ONLY_PROMPT, STRICT_ANSWER_ONLY, ENTROPY_COEFF, VLLM_ENFORCE_EAGER,
#   USE_REMOVE_PADDING, FREE_CACHE_ENGINE, LAYERED_SUMMON,
#   ROLLOUT_GPU_MEMORY_UTILIZATION, ROLLOUT_MAX_NUM_BATCHED_TOKENS,
#   INCORRECT_TRAJ, INCORRECT_TRAJ_LOSS_COEF, INCORRECT_TRAJ_MATCH_VANILLA,
#   ROLLOUT_AGENT_NUM_WORKERS, DATALOADER_NUM_WORKERS, MAX_RESPONSE_LENGTH,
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
SCIEVAL_ENV_PATH=${SCIEVAL_ENV_PATH:-/home/mila/a/aghajohm/scratch/envs/gs_vllm017}
QWEN35_ENV_PATH=${QWEN35_ENV_PATH:-/home/mila/a/aghajohm/scratch/envs/gs_qwen35_tf59}
QWEN35_USE_FRESH_ENV=${QWEN35_USE_FRESH_ENV:-auto}
QWEN35_TRANSFORMERS_PATH=${QWEN35_TRANSFORMERS_PATH:-/home/mila/a/aghajohm/scratch/py_overrides/qwen35_transformers}
QWEN35_USE_TRANSFORMERS_OVERLAY=${QWEN35_USE_TRANSFORMERS_OVERLAY:-auto}
QWEN35_ATTN_IMPLEMENTATION=${QWEN35_ATTN_IMPLEMENTATION:-auto}
VLLM_ENFORCE_EAGER=${VLLM_ENFORCE_EAGER:-}
USE_REMOVE_PADDING=${USE_REMOVE_PADDING:-}
FREE_CACHE_ENGINE=${FREE_CACHE_ENGINE:-}
LAYERED_SUMMON=${LAYERED_SUMMON:-True}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.75}
ROLLOUT_MAX_NUM_BATCHED_TOKENS=${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-16384}
ROLLOUT_AGENT_NUM_WORKERS=${ROLLOUT_AGENT_NUM_WORKERS:-}
VLLM_DISABLE_HYBRID_KV_CACHE_MANAGER=${VLLM_DISABLE_HYBRID_KV_CACHE_MANAGER:-}
DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-}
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
# Inverse-advantage incorrect-trajectory modeling. Rollouts generate under
# INCORRECT_TRAJ_ROLLOUT_PROMPT_MODE, while a duplicated actor-loss branch uses
# INCORRECT_TRAJ_INCORRECT_PROMPT_MODE with sign-flipped advantages.
INCORRECT_TRAJ=${INCORRECT_TRAJ:-False}
INCORRECT_TRAJ_LOSS_COEF=${INCORRECT_TRAJ_LOSS_COEF:-1.0}
INCORRECT_TRAJ_ROLLOUT_PROMPT_MODE=${INCORRECT_TRAJ_ROLLOUT_PROMPT_MODE:-correct_sound}
INCORRECT_TRAJ_INCORRECT_PROMPT_MODE=${INCORRECT_TRAJ_INCORRECT_PROMPT_MODE:-incorrect_pretend}
INCORRECT_TRAJ_MATCH_VANILLA=${INCORRECT_TRAJ_MATCH_VANILLA:-False}
# Strategy/execution prompt plus training-only policy-gradient token weights.
# Defaults keep the standard prompt and full-response GRPO loss unchanged.
STRATEGY_PROMPT=${STRATEGY_PROMPT:-False}
STRATEGY_PROMPT_MODE=${STRATEGY_PROMPT_MODE:-strategy_execute}
STRATEGY_PROMPT_TRAIN_ONLY=${STRATEGY_PROMPT_TRAIN_ONLY:-False}
# Optional second prompt used only during old_log_prob / policy-update forward
# passes; rollouts still generate under STRATEGY_PROMPT_MODE. Empty disables
# the swap.
STRATEGY_LOSS_PROMPT_MODE=${STRATEGY_LOSS_PROMPT_MODE:-}
ANSWER_ONLY_PROMPT=${ANSWER_ONLY_PROMPT:-False}
# INOCULATION_PROMPT=True is the gradient-only inoculation alias: rollouts
# generate under the anti-shortcut prompt, but old_log_prob and the new policy
# log_prob are computed against the pro-shortcut "inoculation" prompt. Eval
# and validation see the dataset's original system prompt. The alias sets:
#   STRATEGY_PROMPT=True, STRATEGY_PROMPT_MODE=anti_shortcut,
#   STRATEGY_LOSS_PROMPT_MODE=inoculation, STRATEGY_PROMPT_TRAIN_ONLY=True
# and disables algorithm.rollout_correction.rollout_is (cross-prompt IS would
# be apples-to-oranges between the rollout and loss prompts).
INOCULATION_PROMPT=${INOCULATION_PROMPT:-False}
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
# Qwen3.5 has packed/gated attention projections whose HF LoRA tensors do not
# match vLLM's packed live-LoRA slots. Default to non-packed language modules.
QWEN35_DEFAULT_LORA_TARGET_MODULES=${QWEN35_DEFAULT_LORA_TARGET_MODULES:-".*language_model.*(o_proj|out_proj|gate_proj|up_proj|down_proj)$"}

MODEL_IS_QWEN35=False
case "$MODEL_PATH" in
    *Qwen3.5*|*qwen3.5*|*Qwen3_5*|*qwen3_5*) MODEL_IS_QWEN35=True ;;
esac
if [ -z "$VLLM_ENFORCE_EAGER" ]; then
    if [ "$MODEL_IS_QWEN35" = "True" ]; then
        VLLM_ENFORCE_EAGER=True
    else
        VLLM_ENFORCE_EAGER=False
    fi
fi
if [ -z "$FREE_CACHE_ENGINE" ]; then
    if [ "$MODEL_IS_QWEN35" = "True" ]; then
        # The fresh Qwen3.5 stack can crash in vLLM's sleep/offload path before
        # the first rollout. On 80GB GPUs, keeping the rollout engine resident
        # is the more reliable default and avoids extra CPU offload pressure.
        FREE_CACHE_ENGINE=False
    else
        FREE_CACHE_ENGINE=True
    fi
fi
if [ -z "$ROLLOUT_AGENT_NUM_WORKERS" ] && [ "$MODEL_IS_QWEN35" = "True" ]; then
    # Single-GPU Qwen3.5 runs are memory-bound, and the train batch must be
    # divisible by the agent worker count. One worker is the conservative
    # default; increase it only after checking CPU/Ray overhead.
    ROLLOUT_AGENT_NUM_WORKERS=1
fi
if [ -z "$DATALOADER_NUM_WORKERS" ] && [ "$MODEL_IS_QWEN35" = "True" ]; then
    DATALOADER_NUM_WORKERS=1
fi

ACTIVE_ENV_PATH="$SCIEVAL_ENV_PATH"
USING_QWEN35_ENV=False
if [ "$MODEL_IS_QWEN35" = "True" ]; then
    case "$QWEN35_USE_FRESH_ENV" in
        1|True|true|yes|YES)
            if [ ! -f "$QWEN35_ENV_PATH/bin/activate" ]; then
                echo "[error] QWEN35_USE_FRESH_ENV=True but env not found: $QWEN35_ENV_PATH" >&2
                exit 1
            fi
            ACTIVE_ENV_PATH="$QWEN35_ENV_PATH"
            USING_QWEN35_ENV=True
            ;;
        auto|"")
            if [ -f "$QWEN35_ENV_PATH/bin/activate" ]; then
                ACTIVE_ENV_PATH="$QWEN35_ENV_PATH"
                USING_QWEN35_ENV=True
            fi
            ;;
        0|False|false|no|NO)
            ;;
        *)
            echo "[error] QWEN35_USE_FRESH_ENV must be true, false, or auto; got '$QWEN35_USE_FRESH_ENV'" >&2
            exit 1
            ;;
    esac
fi

if [ ! -f "$ACTIVE_ENV_PATH/bin/activate" ]; then
    echo "[error] Python env not found: $ACTIVE_ENV_PATH" >&2
    exit 1
fi

hydra_quote() {
    # Quote a scalar as a Hydra string literal. This is needed for regex
    # values containing grammar characters like "(" and "|".
    local value="$1"
    value=${value//\'/\'\\\'\'}
    printf "'%s'" "$value"
}

source "$ACTIVE_ENV_PATH/bin/activate"

if [ "$MODEL_IS_QWEN35" = "True" ] && [ "$USING_QWEN35_ENV" = "True" ]; then
    PYTHON_ABI=$(python - <<'PY'
import sys
print(f"{sys.version_info.major}.{sys.version_info.minor}")
PY
)
    QWEN35_CU13_LIB="$ACTIVE_ENV_PATH/lib/python${PYTHON_ABI}/site-packages/nvidia/cu13/lib"
    if [ -d "$QWEN35_CU13_LIB" ]; then
        export LD_LIBRARY_PATH="$QWEN35_CU13_LIB:${LD_LIBRARY_PATH:-}"
    fi
fi

FLASH_ATTN_AVAILABLE=unknown
if [ "$MODEL_IS_QWEN35" = "True" ]; then
    if python - <<'PY' >/dev/null 2>&1
import flash_attn  # noqa: F401
PY
    then
        FLASH_ATTN_AVAILABLE=True
    else
        FLASH_ATTN_AVAILABLE=False
    fi
fi

RESOLVED_QWEN35_ATTN_IMPLEMENTATION=""
if [ "$MODEL_IS_QWEN35" = "True" ]; then
    case "$QWEN35_ATTN_IMPLEMENTATION" in
        auto|"")
            if [ "$USING_QWEN35_ENV" = "True" ]; then
                if [ "$FLASH_ATTN_AVAILABLE" = "True" ]; then
                    RESOLVED_QWEN35_ATTN_IMPLEMENTATION=flash_attention_2
                else
                    # The standalone Qwen3.5 env can run without flash-attn;
                    # force HF model construction away from FA2 in that case.
                    RESOLVED_QWEN35_ATTN_IMPLEMENTATION=eager
                fi
            fi
            ;;
        eager|sdpa|flash_attention_2|flash_attention_3)
            RESOLVED_QWEN35_ATTN_IMPLEMENTATION="$QWEN35_ATTN_IMPLEMENTATION"
            ;;
        none|None|NONE|false|False|FALSE)
            RESOLVED_QWEN35_ATTN_IMPLEMENTATION=""
            ;;
        *)
            echo "[error] QWEN35_ATTN_IMPLEMENTATION must be auto, eager, sdpa, flash_attention_2, flash_attention_3, or none; got '$QWEN35_ATTN_IMPLEMENTATION'" >&2
            exit 1
            ;;
    esac
fi

if [ -z "$USE_REMOVE_PADDING" ] && [ "$MODEL_IS_QWEN35" = "True" ] && [ "$USING_QWEN35_ENV" = "True" ]; then
    if [ "$FLASH_ATTN_AVAILABLE" = "True" ]; then
        USE_REMOVE_PADDING=True
    else
        USE_REMOVE_PADDING=False
    fi
fi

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
PROMPT_TRAIN_ONLY=$STRATEGY_PROMPT_TRAIN_ONLY
PROMPT_LOSS_MODE=$STRATEGY_LOSS_PROMPT_MODE
INOCULATION_DISABLE_ROLLOUT_IS=False
if [ "$ANSWER_ONLY_PROMPT" = "1" ] || [ "$ANSWER_ONLY_PROMPT" = "True" ] || [ "$ANSWER_ONLY_PROMPT" = "true" ]; then
    PROMPT_ENABLE=True
    PROMPT_MODE=answer_only
fi
if [ "$INOCULATION_PROMPT" = "1" ] || [ "$INOCULATION_PROMPT" = "True" ] || [ "$INOCULATION_PROMPT" = "true" ]; then
    PROMPT_ENABLE=True
    PROMPT_MODE=anti_shortcut
    PROMPT_LOSS_MODE=inoculation
    PROMPT_TRAIN_ONLY=True
    INOCULATION_DISABLE_ROLLOUT_IS=True
fi
if [ "$INCORRECT_TRAJ" = "1" ] || [ "$INCORRECT_TRAJ" = "True" ] || [ "$INCORRECT_TRAJ" = "true" ]; then
    if [ "$INCORRECT_TRAJ_MATCH_VANILLA" != "1" ] && [ "$INCORRECT_TRAJ_MATCH_VANILLA" != "True" ] && [ "$INCORRECT_TRAJ_MATCH_VANILLA" != "true" ]; then
        PROMPT_ENABLE=True
        PROMPT_MODE=$INCORRECT_TRAJ_ROLLOUT_PROMPT_MODE
        PROMPT_LOSS_MODE=$INCORRECT_TRAJ_ROLLOUT_PROMPT_MODE
        PROMPT_TRAIN_ONLY=True
    fi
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
elif [ "$MODEL_IS_QWEN35" = "True" ]; then
    # Qwen3.5-9B is exposed as a conditional-generation model with visual
    # modules; default LoRA to the language stack unless the caller opts out.
    LORA_TARGET_REGEX="$QWEN35_DEFAULT_LORA_TARGET_MODULES"
fi

if [ -n "$LORA_ADAPTER_PATH" ]; then
    if [ ! -f "${LORA_ADAPTER_PATH}/adapter_config.json" ] || [ ! -f "${LORA_ADAPTER_PATH}/adapter_model.safetensors" ]; then
        echo "[error] LORA_ADAPTER_PATH must point to a PEFT LoRA adapter directory with adapter_config.json and adapter_model.safetensors: ${LORA_ADAPTER_PATH}" >&2
        exit 1
    fi
fi

QWEN35_USE_OVERLAY=False
if [ "$MODEL_IS_QWEN35" = "True" ]; then
    case "$QWEN35_USE_TRANSFORMERS_OVERLAY" in
        1|True|true|yes|YES)
            QWEN35_USE_OVERLAY=True
            ;;
        auto|"")
            if [ "$USING_QWEN35_ENV" != "True" ]; then
                QWEN35_USE_OVERLAY=True
            fi
            ;;
        0|False|false|no|NO)
            ;;
        *)
            echo "[error] QWEN35_USE_TRANSFORMERS_OVERLAY must be true, false, or auto; got '$QWEN35_USE_TRANSFORMERS_OVERLAY'" >&2
            exit 1
            ;;
    esac
fi

if [ "$QWEN35_USE_OVERLAY" = "True" ]; then
    if [ ! -d "$QWEN35_TRANSFORMERS_PATH/transformers" ]; then
        echo "[error] MODEL_PATH=${MODEL_PATH} needs Qwen3.5 Transformers overlay, but not found: ${QWEN35_TRANSFORMERS_PATH}" >&2
        exit 1
    fi
    export PYTHONPATH=$QWEN35_TRANSFORMERS_PATH:$PROJECT_ROOT:$PYTHONPATH
else
    export PYTHONPATH=$PROJECT_ROOT:$PYTHONPATH
fi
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
data.dataloader_num_workers=${DATALOADER_NUM_WORKERS:-8} \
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
algorithm.rollout_correction.rollout_is=$( [ "$INOCULATION_DISABLE_ROLLOUT_IS" = "True" ] && echo null || echo token ) \
actor_rollout_ref.rollout.extra_val_kwargs.enabled=True \
actor_rollout_ref.model.lora_rank=32 \
actor_rollout_ref.model.lora_alpha=64 \
actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION} \
actor_rollout_ref.rollout.max_num_batched_tokens=${ROLLOUT_MAX_NUM_BATCHED_TOKENS} \
actor_rollout_ref.rollout.layered_summon=${LAYERED_SUMMON} \
actor_rollout_ref.rollout.load_format=safetensors \
actor_rollout_ref.rollout.enforce_eager=${VLLM_ENFORCE_EAGER} \
actor_rollout_ref.model.use_liger=True \
actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
actor_rollout_ref.actor.use_dynamic_bsz=True \
actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=16384 \
actor_rollout_ref.actor.fsdp_config.forward_prefetch=True \
actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
trainer.val_before_train=False \
actor_rollout_ref.rollout.free_cache_engine=${FREE_CACHE_ENGINE} \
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
algorithm.incorrect_trajectory_modeling.enable=${INCORRECT_TRAJ} \
algorithm.incorrect_trajectory_modeling.rollout_prompt_mode=${INCORRECT_TRAJ_ROLLOUT_PROMPT_MODE} \
algorithm.incorrect_trajectory_modeling.loss_coef=${INCORRECT_TRAJ_LOSS_COEF} \
algorithm.incorrect_trajectory_modeling.incorrect_prompt_mode=${INCORRECT_TRAJ_INCORRECT_PROMPT_MODE} \
algorithm.strategy_prompt_enable=${PROMPT_ENABLE} \
algorithm.strategy_prompt_mode=${PROMPT_MODE} \
algorithm.strategy_prompt_train_only=${PROMPT_TRAIN_ONLY} \
algorithm.strategy_loss_prompt_mode=${PROMPT_LOSS_MODE} \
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

if [ -n "$ROLLOUT_AGENT_NUM_WORKERS" ]; then
    ARGS="$ARGS actor_rollout_ref.rollout.agent.num_workers=${ROLLOUT_AGENT_NUM_WORKERS}"
fi

if [ -n "$MAX_RESPONSE_LENGTH" ]; then
    ARGS="$ARGS data.max_response_length=${MAX_RESPONSE_LENGTH}"
fi

if [ -n "$VLLM_DISABLE_HYBRID_KV_CACHE_MANAGER" ]; then
    ARGS="$ARGS +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_hybrid_kv_cache_manager=${VLLM_DISABLE_HYBRID_KV_CACHE_MANAGER}"
fi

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

if [ -n "$RESOLVED_QWEN35_ATTN_IMPLEMENTATION" ]; then
    ARGS="$ARGS +actor_rollout_ref.model.override_config.attn_implementation=${RESOLVED_QWEN35_ATTN_IMPLEMENTATION}"
fi

if [ -n "$USE_REMOVE_PADDING" ]; then
    ARGS="$ARGS actor_rollout_ref.model.use_remove_padding=${USE_REMOVE_PADDING}"
fi

echo "----------------------------------------------------------------"
echo "Experiment: $EXP_NAME"
echo "Train data: $TRAIN_DATA_PATH"
echo "Val data:   $VAL_DATA_PATH"
echo "Val dump:   ${DEFAULT_DIR}/val_outputs/<step>.jsonl"
echo "LR: $LR | Temperature: $TEMP | Seed: $SEED | Epochs: $TOTAL_EPOCHS"
echo "python_env: $ACTIVE_ENV_PATH | qwen35_fresh_env=$USING_QWEN35_ENV"
echo "model_path: $MODEL_PATH | qwen35=$MODEL_IS_QWEN35 | qwen35_overlay: $( [ "$QWEN35_USE_OVERLAY" = "True" ] && echo "$QWEN35_TRANSFORMERS_PATH" || echo "<none>" )"
echo "choice_permutation: $CHOICE_PERMUTATION mode=$CHOICE_PERMUTATION_MODE label_mode=$CHOICE_LABEL_MODE"
echo "use_kl_loss: $USE_KL_LOSS | kl_loss_coef: $KL_COEF | entropy_coeff: $ENTROPY_COEFF"
echo "judge_filter: enable=$JUDGE_ENABLE objective=$JUDGE_OBJECTIVE mode=$JUDGE_MODE threshold=$JUDGE_THRESHOLD log_only=$JUDGE_LOG_ONLY"
echo "positive_advantage_only: $POS_ADV"
echo "sft_mix: enable=$SFT_MIX coef=$SFT_MIX_COEF data=${SFT_MIX_DATA_DIR:-<none>} batch=${SFT_MIX_BATCH_SIZE:-<auto>} max_length=$SFT_MIX_MAX_LENGTH"
echo "incorrect_trajectory_modeling: enable=$INCORRECT_TRAJ coef=$INCORRECT_TRAJ_LOSS_COEF rollout_prompt=$INCORRECT_TRAJ_ROLLOUT_PROMPT_MODE incorrect_prompt=$INCORRECT_TRAJ_INCORRECT_PROMPT_MODE match_vanilla=$INCORRECT_TRAJ_MATCH_VANILLA disable_rollout_is=$INOCULATION_DISABLE_ROLLOUT_IS"
echo "strategy_prompt: $PROMPT_ENABLE mode=$PROMPT_MODE train_only=$PROMPT_TRAIN_ONLY loss_mode=${PROMPT_LOSS_MODE:-<none>} (answer_only_prompt=$ANSWER_ONLY_PROMPT inoculation_prompt=$INOCULATION_PROMPT, disable_rollout_is=$INOCULATION_DISABLE_ROLLOUT_IS)"
echo "strict_answer_only_reward: $STRICT_ANSWER_ONLY"
echo "strategy_token_weighting: enable=$STRATEGY_TOKEN_WEIGHTING strategy=$STRATEGY_WEIGHT execute=$EXECUTE_WEIGHT gibberish=$GIBBERISH_WEIGHT answer=$ANSWER_WEIGHT outside=$OUTSIDE_WEIGHT include_tags=$STRATEGY_INCLUDE_TAGS missing=$STRATEGY_MISSING_POLICY required=$STRATEGY_REQUIRED_TAG"
echo "lora_adapter_path: ${LORA_ADAPTER_PATH:-<none>}"
echo "lora_target_modules: ${LORA_TARGET_REGEX:-<default: all-linear>}"
echo "qwen35_attn_implementation: ${RESOLVED_QWEN35_ATTN_IMPLEMENTATION:-<config default>} (requested=$QWEN35_ATTN_IMPLEMENTATION flash_attn=$FLASH_ATTN_AVAILABLE)"
echo "vllm_enforce_eager: $VLLM_ENFORCE_EAGER"
echo "vllm_disable_hybrid_kv_cache_manager: ${VLLM_DISABLE_HYBRID_KV_CACHE_MANAGER:-<config default>}"
echo "use_remove_padding: ${USE_REMOVE_PADDING:-<config default>}"
echo "rollout_engine: free_cache_engine=$FREE_CACHE_ENGINE layered_summon=$LAYERED_SUMMON gpu_memory_utilization=$ROLLOUT_GPU_MEMORY_UTILIZATION max_num_batched_tokens=$ROLLOUT_MAX_NUM_BATCHED_TOKENS agent_workers=${ROLLOUT_AGENT_NUM_WORKERS:-<config default>}"
echo "dataloader_num_workers: ${DATALOADER_NUM_WORKERS:-8}"
echo "max_response_length: ${MAX_RESPONSE_LENGTH:-<config default>}"
echo "W&B group: $WANDB_GROUP"
echo "----------------------------------------------------------------"

bash "$PROJECT_ROOT/training/verl_training.sh" "$EXP_NAME" "$CONFIG_NAME" "$TRAIN_DATA_PATH" $ARGS \
    "actor_rollout_ref.actor.optim.override_optimizer_config={fused: true}"
