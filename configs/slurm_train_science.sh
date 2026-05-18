#!/bin/bash
#SBATCH --job-name=science-sft
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --account=grp_cbaral
#SBATCH --output=logs/slurm_science_sft_%j.out
#SBATCH --error=logs/slurm_science_sft_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=ngangada@asu.edu

# ============================================================
# SLURM job: Train science specialist via LoRA SFT
# Single A100 (80GB) — Qwen3-4B + LoRA fits easily in fp16
# ============================================================

set -euo pipefail

echo "======================================================"
echo "Job ID       : $SLURM_JOB_ID"
echo "Node         : $(hostname)"
echo "GPU          : $CUDA_VISIBLE_DEVICES"
echo "Start time   : $(date)"
echo "======================================================"

BASE=/scratch/ngangada/portfolio/multi-agent-system
cd $BASE

source ~/.bashrc
conda activate ~/envs/gsm8k_agent

export HF_HOME=/scratch/ngangada/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
export WANDB_MODE=online
export CUDA_VISIBLE_DEVICES=0

mkdir -p logs checkpoints/science_specialist

python scripts/train_science_specialist.py \
    --config configs/lora_config.yaml

echo "======================================================"
echo "Training complete. End time: $(date)"
echo "======================================================"
