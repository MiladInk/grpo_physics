#!/bin/bash
# Submit 3 seed runs for the across-epoch choice permutation experiment.
# LR=3e-5, TEMP=0.7, choice_permutation=True, choice_permutation_mode=across_epoch.
# All copies in a GRPO group see the same choice order; order changes per epoch.
# Seeds: 0, 1, 2.
# Usage: bash submit_across_epoch_seeds.sh
# Optional: set RUN_SUFFIX (e.g. fix1) for fresh experiment names/W&B group names.

REPO=/home/mila/a/aghajohm/repos/generalization_slope_different_order
RUN_SUFFIX=${RUN_SUFFIX:-fix1}
JOB_SUFFIX="-$RUN_SUFFIX"
mkdir -p /home/mila/a/aghajohm/scratch/slurm_logs

echo "=== Bio Across-Epoch Seeds (LR=3e-5, TEMP=0.7, choice_permutation_mode=across_epoch, suffix=${RUN_SUFFIX}) ==="
for SEED in 0 1 2; do
    sbatch --job-name="bio-acrossepoch${JOB_SUFFIX}-seed${SEED}" \
           --export=ALL,SEED=${SEED},RUN_SUFFIX=${RUN_SUFFIX} \
           ${REPO}/slurm_across_epoch_seed_job.sh
    echo "  Submitted seed ${SEED}"
done

echo ""
echo "Submitted 3 jobs. Check with: squeue -u \$USER"
echo "Logs:        ~/scratch/slurm_logs/bio-acrossepoch${JOB_SUFFIX}-seed*"
echo "Checkpoints: ~/scratch/ttrl_runs/GRPO-bio-acrossepoch-${RUN_SUFFIX}-seed*/"
echo "Wandb group: bio-acrossepoch-seeds-${RUN_SUFFIX}"
