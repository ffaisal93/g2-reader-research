#!/bin/bash
#SBATCH -J b109-summary
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH -t 00:05:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b109_visdom_b47_generic_2271/logs/summary_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b109_visdom_b47_generic_2271/logs/summary_%j.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b109_visdom_b47_generic_2271
export HOME=/tmp/b109_summary_${SLURM_JOB_ID} PYTHONPATH=$PROJECT
mkdir -p "$HOME"
"$ROOT/multilingual_uncertainty/.venv/bin/python" "$PROJECT/systems/b104_visdom_reader/summarize.py" --experiment "$EXP" --q3-label 'Qwen3 B47' --q35-label 'Qwen3.5 B47' --q3-model 'Qwen3 B47 merged' --q35-model 'Qwen3.5 B47 raw merged' --title-suffix ' with B47 readers'
