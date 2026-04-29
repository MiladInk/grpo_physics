#!/bin/bash
# Continue the 3 bio-difforder seed runs for 60 more epochs (31-90).
# Resumes from existing step-420 checkpoints via resume_mode=auto.
# Same wandb group (bio-difforder-seeds) so curves stitch seamlessly.
# Usage: bash submit_difforder_seeds_cont.sh

REPO=/home/mila/a/aghajohm/repos/generalization_slope_different_order
mkdir -p /home/mila/a/aghajohm/scratch/slurm_logs

echo "=== Bio Different-Order Seeds Continuation (epochs 31-90) ==="
for SEED in 0 1 2; do
    sbatch --job-name="bio-difforder-cont-seed${SEED}" \
           --export=ALL,SEED=${SEED} \
           ${REPO}/slurm_difforder_seed_cont_job.sh
    echo "  Submitted seed ${SEED}"
done

echo ""
echo "Submitted 3 continuation jobs. Check with: squeue -u \$USER"
echo "Logs:        ~/scratch/slurm_logs/bio-difforder-cont-seed*"
echo "Checkpoints: ~/scratch/ttrl_runs/GRPO-bio-difforder-seed*/"
echo "Wandb group: bio-difforder-seeds"
