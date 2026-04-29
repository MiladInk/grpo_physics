#!/bin/bash
# Submit 3 seed runs for chemistry: baseline and different-order.
# LR=3e-5, TEMP=0.7, suffix=fix1 by default.
# Usage: bash submit_chemistry_seeds.sh

REPO=/home/mila/a/aghajohm/repos/generalization_slope_different_order
RUN_SUFFIX=${RUN_SUFFIX:-fix1}
JOB_SUFFIX="-$RUN_SUFFIX"
mkdir -p /home/mila/a/aghajohm/scratch/slurm_logs

echo "=== Chemistry Baseline Seeds (LR=3e-5, TEMP=0.7, suffix=${RUN_SUFFIX}) ==="
for SEED in 0 1 2; do
    sbatch --job-name="chem-baseline${JOB_SUFFIX}-seed${SEED}" \
           --export=ALL,SEED=${SEED},RUN_SUFFIX=${RUN_SUFFIX} \
           ${REPO}/slurm_chemistry_baseline_seed_job.sh
    echo "  Submitted seed ${SEED}"
done

echo ""
echo "=== Chemistry Different-Order Seeds (LR=3e-5, TEMP=0.7, choice_permutation=True, suffix=${RUN_SUFFIX}) ==="
for SEED in 0 1 2; do
    sbatch --job-name="chem-difforder${JOB_SUFFIX}-seed${SEED}" \
           --export=ALL,SEED=${SEED},RUN_SUFFIX=${RUN_SUFFIX} \
           ${REPO}/slurm_chemistry_different_order_seed_job.sh
    echo "  Submitted seed ${SEED}"
done

echo ""
echo "Submitted 6 jobs total. Check with: squeue -u \$USER"
echo "Logs:        ~/scratch/slurm_logs/chem-*${JOB_SUFFIX}-seed*"
echo "Checkpoints: ~/scratch/ttrl_runs/GRPO-chemistry-*-${RUN_SUFFIX}-seed*/"
echo "Wandb groups: chemistry-baseline-seeds-${RUN_SUFFIX}, chemistry-difforder-seeds-${RUN_SUFFIX}"
