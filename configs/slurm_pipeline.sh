#!/bin/bash
#SBATCH --job-name=mas-pipeline
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --account=grp_cbaral
#SBATCH --output=logs/slurm_pipeline_%j.out
#SBATCH --error=logs/slurm_pipeline_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=ngangada@asu.edu

# ============================================================
# SLURM job: Run multi-agent HotpotQA pipeline
# 2x A100 | Orchestrator on GPU 0, 3 specialists on GPU 1
# ============================================================

set -euo pipefail

echo "======================================================"
echo "Job ID       : $SLURM_JOB_ID"
echo "Node         : $(hostname)"
echo "GPUs         : $CUDA_VISIBLE_DEVICES"
echo "Start time   : $(date)"
echo "======================================================"

# ---- Environment ----
BASE=/scratch/ngangada/portfolio/multi-agent-system
cd $BASE

source ~/.bashrc
conda activate ~/envs/gsm8k_agent

export HF_HOME=/scratch/ngangada/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
export LOG_DIR=$BASE/logs
export WANDB_MODE=online
export CUDA_VISIBLE_DEVICES=0,1

mkdir -p logs results/eval

# ---- Run pipeline ----
python scripts/run_pipeline.py \
    --agents-config configs/agents_config.yaml \
    --data-config configs/hotpotqa_config.yaml \
    --n-examples 1000 \
    --output-dir results/eval/run_$SLURM_JOB_ID

echo "======================================================"
echo "Pipeline complete. End time: $(date)"
echo "======================================================"
