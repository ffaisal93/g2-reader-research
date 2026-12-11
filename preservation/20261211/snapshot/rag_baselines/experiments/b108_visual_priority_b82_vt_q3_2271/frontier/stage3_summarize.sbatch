#!/bin/bash
#SBATCH -J b108-summary
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH -t 00:05:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b108_visual_priority_b82_vt_q3_2271/logs/summary_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b108_visual_priority_b82_vt_q3_2271/logs/summary_%j.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b108_visual_priority_b82_vt_q3_2271
export HOME=/tmp/b108_summary_${SLURM_JOB_ID} PYTHONPATH=$PROJECT
mkdir -p "$HOME"
"$ROOT/multilingual_uncertainty/.venv/bin/python" "$PROJECT/systems/b105_prompt_b82_vt/summarize.py" --experiment "$EXP"
