#!/bin/bash
#SBATCH -J b361-timing-controller
#SBATCH -p service
#SBATCH --qos=develop
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH -t 02:00:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b361_matched_all_method_timing/logs/controller-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b361_matched_all_method_timing/logs/controller-%j.err
set -euo pipefail
export PYTHONPATH=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd "$PYTHONPATH"
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -u -B -m systems.b361_matched_all_method_timing.workflow
