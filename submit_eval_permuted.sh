#!/bin/bash
# Submit eval_checkpoint_permuted jobs for biology and physics runs.
# One job per run_dir — vLLM is loaded once and all checkpoints in the run are evaluated.
#
# Usage: bash submit_eval_permuted.sh

REPO=/home/mila/a/aghajohm/repos/generalization_slope_different_order
TTRL=/home/mila/a/aghajohm/scratch/ttrl_runs
mkdir -p /home/mila/a/aghajohm/scratch/slurm_logs

# ── Biology baseline ──────────────────────────────────────────────────────────
echo "=== Biology baseline (bio-base) ==="
for SEED in 0; do
    RUN_DIR="${TTRL}/GRPO-bio-base-seed${SEED}-lr3e-5-temp0.7"
    if [ ! -d "$RUN_DIR" ]; then
        echo "  SKIP (not found): $RUN_DIR"
        continue
    fi
    sbatch --job-name="evalperm-bio-base-s${SEED}" \
           --export=ALL,RUN_DIR="${RUN_DIR}",DATASET=biology \
           "${REPO}/slurm_eval_permuted_job.sh"
    echo "  Submitted seed ${SEED}: $RUN_DIR"
done

# ── Biology different-order ───────────────────────────────────────────────────
echo ""
echo "=== Biology different-order (bio-difforder-fix8) ==="
for SEED in 0; do
    RUN_DIR="${TTRL}/GRPO-bio-difforder-fix8-seed${SEED}-lr3e-5-temp0.7"
    if [ ! -d "$RUN_DIR" ]; then
        echo "  SKIP (not found): $RUN_DIR"
        continue
    fi
    sbatch --job-name="evalperm-bio-diff-s${SEED}" \
           --export=ALL,RUN_DIR="${RUN_DIR}",DATASET=biology \
           "${REPO}/slurm_eval_permuted_job.sh"
    echo "  Submitted seed ${SEED}: $RUN_DIR"
done

# ── Physics baseline ──────────────────────────────────────────────────────────
echo ""
echo "=== Physics baseline ==="
for SEED in 0; do
    RUN_DIR="${TTRL}/GRPO-physics-baseline-fix1-seed${SEED}-lr3e-5-temp0.7"
    if [ ! -d "$RUN_DIR" ]; then
        echo "  SKIP (not found): $RUN_DIR"
        continue
    fi
    sbatch --job-name="evalperm-phy-base-s${SEED}" \
           --export=ALL,RUN_DIR="${RUN_DIR}",DATASET=physics \
           "${REPO}/slurm_eval_permuted_job.sh"
    echo "  Submitted seed ${SEED}: $RUN_DIR"
done

# ── Physics different-order ───────────────────────────────────────────────────
echo ""
echo "=== Physics different-order ==="
for SEED in 0; do
    RUN_DIR="${TTRL}/GRPO-physics-difforder-fix1-seed${SEED}-lr3e-5-temp0.7"
    if [ ! -d "$RUN_DIR" ]; then
        echo "  SKIP (not found): $RUN_DIR"
        continue
    fi
    sbatch --job-name="evalperm-phy-diff-s${SEED}" \
           --export=ALL,RUN_DIR="${RUN_DIR}",DATASET=physics \
           "${REPO}/slurm_eval_permuted_job.sh"
    echo "  Submitted seed ${SEED}: $RUN_DIR"
done

echo ""
echo "Done. Check with: squeue -u \$USER"
echo "Logs:    ~/scratch/slurm_logs/evalperm-*"
echo "Outputs: ~/scratch/eval_permuted/<run_name>/"
