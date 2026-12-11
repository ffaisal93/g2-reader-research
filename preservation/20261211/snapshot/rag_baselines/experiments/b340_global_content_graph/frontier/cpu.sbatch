#!/bin/bash
#SBATCH -J g2-global-merge
#SBATCH -p service
#SBATCH --qos=develop
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH -t 02:00:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b340_global_content_graph/logs/merge-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b340_global_content_graph/logs/merge-%A_%a.err
set -euo pipefail
export PYTHONPATH=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
cd "$PYTHONPATH"
/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -B -c 'import os; from systems.b340_global_content_graph.graph import merge; merge(int(os.environ["G2_ITERATION"]))'
