#!/bin/bash
#SBATCH --partition=long
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=6
#SBATCH --mem=48G --gres=gpu:a100l:1 --time=48:00:00
#SBATCH --output=/home/mila/a/aghajohm/scratch/slurm_logs/%x-%j.out
#SBATCH --error=/home/mila/a/aghajohm/scratch/slurm_logs/%x-%j.err

cd /home/mila/a/aghajohm/repos/generalization_slope_different_order
bash run_chemistry_different_order_seed.sh "$SEED"
