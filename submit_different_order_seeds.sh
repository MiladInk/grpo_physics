#!/bin/bash
# Submit 3 seed runs for the different-order (choice permutation) experiment.
# LR=3e-5, TEMP=0.7, choice_permutation=True. Seeds: 0, 1, 2.
# Usage: bash submit_different_order_seeds.sh

REPO=/home/mila/a/aghajohm/repos/generalization_slope_different_order
mkdir -p /home/mila/a/aghajohm/scratch/slurm_logs

echo "=== Bio Different-Order Seeds (LR=3e-5, TEMP=0.7, choice_permutation=True) ==="
for SEED in 0 1 2; do
    sbatch --job-name="bio-difforder-seed${SEED}" \
           --export=ALL,SEED=${SEED} \
           ${REPO}/slurm_different_order_seed_job.sh
    echo "  Submitted seed ${SEED}"
done

echo ""
echo "Submitted 3 jobs. Check with: squeue -u \$USER"
echo "Logs:        ~/scratch/slurm_logs/bio-difforder-seed*"
echo "Checkpoints: ~/scratch/ttrl_runs/GRPO-bio-difforder-seed*/"
echo "Wandb group: bio-difforder-seeds"
