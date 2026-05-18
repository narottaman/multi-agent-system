#!/bin/bash
#SBATCH --job-name=mas-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --account=grp_cbaral
#SBATCH --output=logs/slurm_eval_%j.out
#SBATCH --error=logs/slurm_eval_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ngangada@asu.edu

# ============================================================
# SLURM job: Standalone evaluation (post-pipeline)
# Reads predictions.json and produces eval_report.json
# No GPU needed in theory; requesting 1 for torch imports
# ============================================================

set -euo pipefail

BASE=/scratch/ngangada/portfolio/multi-agent-system
cd $BASE

source ~/.bashrc
conda activate ~/envs/gsm8k_agent

export HF_HOME=/scratch/ngangada/hf_cache

# Edit RUN_DIR to point to your pipeline run
RUN_DIR=results/eval/run_${1:-latest}

python scripts/eval_multiagent.py \
    --predictions $RUN_DIR/predictions.json \
    --baseline-predictions results/eval/baseline_predictions.json \
    --output-dir $RUN_DIR

echo "Eval complete. Report at $RUN_DIR/eval_report.json"
