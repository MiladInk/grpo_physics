#!/bin/bash
# LoRA SFT on a sciknoweval SFT parquet produced by data/sft/generate_sft_sciknoweval.py.
#
# Usage: bash run_scieval_sft_seed.sh SEED
# Required env:
#   SFT_DATA_DIR   - dir under ourdatasets/sciknoweval_sft/ containing train.parquet
#                    (e.g. chemistry-A-qwen3-8b-n8-v1)
# Optional env:
#   MODEL_PATH     (default Qwen/Qwen3-8B)
#   LR             (default 1e-4)
#   TOTAL_EPOCHS   (default 3, or a large cap when TOTAL_STEPS is set)
#   TOTAL_STEPS    (optional exact optimizer-step budget; e.g. 2000)
#   TRAIN_BATCH    (default 32)
#   MICRO_BATCH    (default 2)
#   MAX_LENGTH     (default 4096)
#   LORA_RANK      (default 32)
#   LORA_ALPHA     (default 64)
#   SAVE_FREQ      (default 12 steps; -1 to save only at end)
#   MAX_CKPT_TO_KEEP (optional checkpoint rotation cap)
#   N_GPUS         (default 1; torchrun processes and trainer.n_gpus_per_node)
#   RUN_SUFFIX

set -e

SEED=${1:?need SEED (e.g. 0)}
SFT_DATA_DIR=${SFT_DATA_DIR:?need SFT_DATA_DIR (dir under ourdatasets/sciknoweval_sft/)}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-8B}
LR=${LR:-1e-4}
TOTAL_STEPS=${TOTAL_STEPS:-}
if [ -z "${TOTAL_EPOCHS:-}" ]; then
    if [ -n "$TOTAL_STEPS" ]; then
        TOTAL_EPOCHS=999999
    else
        TOTAL_EPOCHS=3
    fi
fi
TRAIN_BATCH=${TRAIN_BATCH:-32}
MICRO_BATCH=${MICRO_BATCH:-2}
MAX_LENGTH=${MAX_LENGTH:-4096}
LORA_RANK=${LORA_RANK:-32}
LORA_ALPHA=${LORA_ALPHA:-64}
SAVE_FREQ=${SAVE_FREQ:-12}
MAX_CKPT_TO_KEEP=${MAX_CKPT_TO_KEEP:-}
N_GPUS=${N_GPUS:-1}
RUN_SUFFIX=${RUN_SUFFIX:-}

source /home/mila/a/aghajohm/scratch/envs/gs_vllm017/bin/activate

export PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
export PYTHONPATH=$PROJECT_ROOT:$PYTHONPATH
export HF_HOME=/home/mila/a/aghajohm/scratch/hf_home
export TORCHINDUCTOR_CACHE_DIR=/home/mila/a/aghajohm/scratch/torchinductor_cache
export TOKENIZERS_PARALLELISM=true
export WANDB_ENTITY=miladink
export NCCL_DEBUG=WARN

TRAIN_PARQUET="${PROJECT_ROOT}/ourdatasets/sciknoweval_sft/${SFT_DATA_DIR}/train.parquet"
VAL_PARQUET="${TRAIN_PARQUET}"   # no separate val split; reuse train for loss tracking

if [ ! -f "$TRAIN_PARQUET" ]; then
    echo "[error] $TRAIN_PARQUET not found" >&2
    exit 1
fi

TAG="${SFT_DATA_DIR//-/_}"
SUFFIX_PART=""
[ -n "$RUN_SUFFIX" ] && SUFFIX_PART="-$RUN_SUFFIX"
EXP_NAME="SFT-${TAG}${SUFFIX_PART}-seed${SEED}-lr${LR}"
SAVE_DIR="/home/mila/a/aghajohm/scratch/ttrl_runs/${EXP_NAME}"
mkdir -p "$SAVE_DIR"

echo "=== SFT run ==="
echo "data:   $TRAIN_PARQUET"
echo "model:  $MODEL_PATH"
echo "save:   $SAVE_DIR"
echo "epochs: $TOTAL_EPOCHS  lr: $LR  batch: ${TRAIN_BATCH} (micro ${MICRO_BATCH})"
echo "gpus:   $N_GPUS"
if [ -n "$TOTAL_STEPS" ]; then
    echo "steps:  $TOTAL_STEPS"
fi

EXTRA_ARGS=()
if [ -n "$TOTAL_STEPS" ]; then
    EXTRA_ARGS+=(trainer.total_training_steps=${TOTAL_STEPS})
fi
if [ -n "$MAX_CKPT_TO_KEEP" ]; then
    EXTRA_ARGS+=(trainer.max_ckpt_to_keep=${MAX_CKPT_TO_KEEP})
fi

torchrun --standalone --nnodes=1 --nproc_per_node=${N_GPUS} \
    -m verl.trainer.fsdp_sft_trainer \
    data.train_files="$TRAIN_PARQUET" \
    data.val_files="$VAL_PARQUET" \
    data.multiturn.enable=true \
    data.multiturn.messages_key=messages \
    +data.apply_chat_template_kwargs.enable_thinking=false \
    +data.multiturn.apply_chat_template_kwargs.ignore_input_ids_mismatch=true \
    +data.ignore_input_ids_mismatch=true \
    data.train_batch_size=${TRAIN_BATCH} \
    data.micro_batch_size_per_gpu=${MICRO_BATCH} \
    data.max_length=${MAX_LENGTH} \
    data.truncation=right \
    model.partial_pretrain="$MODEL_PATH" \
    model.trust_remote_code=True \
    model.lora_rank=${LORA_RANK} \
    model.lora_alpha=${LORA_ALPHA} \
    model.target_modules=all-linear \
    model.strategy=fsdp \
    model.fsdp_config.model_dtype=bfloat16 \
    model.use_liger=True \
    optim.lr=${LR} \
    trainer.default_local_dir="$SAVE_DIR" \
    trainer.project_name=sciknoweval-sft \
    trainer.experiment_name="$EXP_NAME" \
    trainer.total_epochs=${TOTAL_EPOCHS} \
    trainer.logger='[console,wandb]' \
    trainer.seed=${SEED} \
    trainer.save_freq=${SAVE_FREQ} \
    trainer.n_gpus_per_node=${N_GPUS} \
    use_remove_padding=true \
    "${EXTRA_ARGS[@]}"
