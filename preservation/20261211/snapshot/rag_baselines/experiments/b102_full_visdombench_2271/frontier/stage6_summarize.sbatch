#!/bin/bash
#SBATCH -J b102-summary
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:05:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b102_full_visdombench_2271/logs/summary_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b102_full_visdombench_2271/logs/summary_%j.err

set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
EXP=$PROJECT/experiments/b102_full_visdombench_2271
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python
export HOME=/tmp/b102_summary_${SLURM_JOB_ID} PYTHONPATH=$PROJECT
mkdir -p "$HOME"
"$PY" "$PROJECT/systems/b102_full_visdombench/summarize.py" --project "$PROJECT" --experiment "$EXP"
echo "full VisDoMBench summary PASS"
