#!/bin/bash
#SBATCH -J b339-policy-cpu
#SBATCH -p service
#SBATCH --qos=develop
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH -t 02:00:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b339_complete_model_suite/logs/cpu-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b339_complete_model_suite/logs/cpu-%A_%a.err
set -euo pipefail
export PYTHONPATH=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 HF_HUB_OFFLINE=1
cd "$PYTHONPATH"
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -u -B -m systems.b339_complete_model_suite.cpu
