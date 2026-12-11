#!/bin/bash
#SBATCH -J b356-cal-report
#SBATCH -p service
#SBATCH --qos=develop
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH -t 00:30:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b356_gemma_three_adaptive/logs/%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b356_gemma_three_adaptive/logs/%j.err
set -euo pipefail
export PYTHONPATH=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 HF_HUB_OFFLINE=1
cd "$PYTHONPATH"
/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -u -B -m systems.b356_gemma_three_adaptive.run "$PHASE"
