#!/bin/bash
# Usage: ./run_across_epoch_seed.sh SEED
#
# GRPO run with across-epoch choice permutation.
# All copies in a GRPO group share the same choice order; the order changes
# each time the question is re-sampled (i.e. across epochs).
# Fixed: LR=3e-5, TEMP=0.7, choice_permutation_mode=across_epoch. Only seed varies.
# Optional: set RUN_SUFFIX (e.g. fix1) to create distinct experiment/checkpoint/W&B names.

SEED=${1:?need SEED (e.g. 0)}
RUN_SUFFIX=${RUN_SUFFIX:-}

# =============================================================================
# ACTIVATE ENV
# =============================================================================
source /home/mila/a/aghajohm/scratch/envs/gs_vllm017/bin/activate

# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG_NAME="baseline_grpo"

DATA_PATH="ourdatasets/sciknoweval/biology"

LR=3e-5
TEMP=0.7
TRAIN_BATCH_SIZE=32
ROLLOUT_BATCH_SIZE=8
MINI_BATCH_SIZE=8
MODEL_PATH="Qwen/Qwen3-8B"

SUFFIX_PART=""
if [ -n "$RUN_SUFFIX" ]; then
    SUFFIX_PART="-$RUN_SUFFIX"
fi

EXP_NAME="GRPO-bio-acrossepoch${SUFFIX_PART}-seed${SEED}-lr${LR}-temp${TEMP}"
WANDB_GROUP="bio-acrossepoch-seeds${SUFFIX_PART}"

# =============================================================================
# SETUP
# =============================================================================

export PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
export PYTHONPATH=$PROJECT_ROOT:$PYTHONPATH

export USER=${USER:-$(whoami)}
export TASK="$DATA_PATH"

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

# =============================================================================
# DATA — ensure split JSON/parquet include choices_raw for permutation training
# =============================================================================

python "$PROJECT_ROOT/scripts/prepare_sciknoweval_choice_data.py" \
    --data_dir "${PROJECT_ROOT}/${DATA_PATH}" \
    --domain Biology

# =============================================================================
# EXECUTION
# =============================================================================

SCRATCH=/home/mila/a/aghajohm/scratch

ARGS="hydra.run.dir=${SCRATCH}/hydra_outputs/${EXP_NAME} \
ray_kwargs.ray_init.num_cpus=6 \
+ray_kwargs.ray_init.include_dashboard=False \
trainer.n_gpus_per_node=1 \
actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
data.train_files=[\"${PROJECT_ROOT}/${DATA_PATH}/train.parquet\"] \
data.val_files=[\"${PROJECT_ROOT}/${DATA_PATH}/test.parquet\"] \
data.train_batch_size=$TRAIN_BATCH_SIZE \
data.seed=${SEED} \
trainer.total_epochs=90 \
trainer.group_name=${WANDB_GROUP} \
trainer.wandb_tags=[${WANDB_GROUP}] \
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
actor_rollout_ref.rollout.choice_permutation=True \
actor_rollout_ref.rollout.choice_permutation_mode=across_epoch \
actor_rollout_ref.actor.use_torch_compile=False \
trainer.save_freq=5 \
trainer.max_actor_ckpt_to_keep=3 \
trainer.default_local_dir=${SCRATCH}/ttrl_runs/${EXP_NAME}"

echo "----------------------------------------------------------------"
echo "Starting GRPO Bio Across-Epoch Choice Permutation"
echo "Experiment: $EXP_NAME"
echo "LR: $LR | Temperature: $TEMP | Seed: $SEED"
echo "Run suffix: ${RUN_SUFFIX:-<none>}"
echo "Data: $DATA_PATH"
echo "Model: $MODEL_PATH"
echo "choice_permutation: True | choice_permutation_mode: across_epoch"
echo "W&B group: $WANDB_GROUP"
echo "ENV: $(which python) ($(python --version 2>&1))"
echo "vLLM: $(python -c 'import vllm; print(vllm.__version__)' 2>/dev/null)"
echo "----------------------------------------------------------------"

bash "$PROJECT_ROOT/training/verl_training.sh" "$EXP_NAME" "$CONFIG_NAME" "$DATA_PATH" $ARGS \
    "actor_rollout_ref.actor.optim.override_optimizer_config={fused: true}"
