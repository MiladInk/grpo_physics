#!/bin/bash

REPO=/home/mila/a/aghajohm/repos/generalization_slope_different_order
RUN_SUFFIX=${RUN_SUFFIX:-fix1}
JOB_SUFFIX="-$RUN_SUFFIX"
mkdir -p /home/mila/a/aghajohm/scratch/slurm_logs

echo "=== Physics Across-Epoch Seeds (LR=3e-5, TEMP=0.7, choice_permutation_mode=across_epoch, suffix=${RUN_SUFFIX}) ==="
for SEED in 0 1 2; do
    sbatch --job-name="physics-acrossepoch${JOB_SUFFIX}-seed${SEED}" \
           --export=ALL,SEED=${SEED},RUN_SUFFIX=${RUN_SUFFIX} \
           ${REPO}/slurm_physics_across_epoch_seed_job.sh
    echo "  Submitted seed ${SEED}"
done

echo ""
echo "Submitted 3 jobs. Check with: squeue -u \$USER"
echo "Logs:        ~/scratch/slurm_logs/physics-acrossepoch${JOB_SUFFIX}-seed*"
echo "Checkpoints: ~/scratch/ttrl_runs/GRPO-physics-acrossepoch-${RUN_SUFFIX}-seed*/"
echo "Wandb group: physics-acrossepoch-seeds-${RUN_SUFFIX}"
