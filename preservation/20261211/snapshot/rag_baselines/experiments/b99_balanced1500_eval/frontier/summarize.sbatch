#!/bin/bash
#SBATCH -J b99-summary
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:05:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b99_balanced1500_eval/logs/summary_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b99_balanced1500_eval/logs/summary_%j.err
set -euo pipefail
PROJECT=/lustre/orion/lrn088/scratch/faisalf/rag_baselines;PY=/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python;EXP=$PROJECT/experiments/b99_balanced1500_eval
export PYTHONPATH=$PROJECT HOME=/tmp/b99_summary_${SLURM_JOB_ID};mkdir -p "$HOME"
"$PY" "$PROJECT/systems/b99_balanced1500_eval/summarize.py" --experiment "$EXP"
