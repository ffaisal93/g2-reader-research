#!/bin/bash
#SBATCH -J b82_finalize
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH -t 00:05:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b82_modular_agent/logs/finalize_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b82_modular_agent/logs/finalize_%j.err
set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
SYSTEM=$PROJECT/systems/b82_modular_agent
EXPERIMENT=$PROJECT/experiments/b82_modular_agent
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python
"$PY" "$SYSTEM/finalize_teacher.py" --pilot "$PROJECT/experiments/b81_agentic_2b_pilot/data/pilot" --teacher "$EXPERIMENT/data/teacher"
"$PY" "$SYSTEM/build_datasets.py" --pilot "$PROJECT/experiments/b81_agentic_2b_pilot/data/pilot" \
  --teacher "$EXPERIMENT/data/teacher" --output "$EXPERIMENT/data/llamafactory"
echo "B82 teacher finalization PASS"
