#!/bin/bash
#SBATCH --partition=long
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=16
#SBATCH --mem=128G --gres=gpu:a100l:4 --time=04:00:00
#SBATCH --output=/home/mila/a/aghajohm/scratch/slurm_logs/%x-%j.out
#SBATCH --error=/home/mila/a/aghajohm/scratch/slurm_logs/%x-%j.err

cd /home/mila/a/aghajohm/repos/generalization_slope_different_order
export N_GPUS=${N_GPUS:-4}
bash run_scieval_sft_seed.sh "$SEED"
