#!/bin/bash
#SBATCH -J bge7-embed
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH -t 00:30:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b334_bge7/logs/embed-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b334_bge7/logs/embed-%j.err
set -euo pipefail
export PYTHONPATH=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
cd "$PYTHONPATH"
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash -c 'export HIP_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}; unset ROCR_VISIBLE_DEVICES; exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -B -m systems.b334_bge7.embed worker --rank "$SLURM_PROCID"'
