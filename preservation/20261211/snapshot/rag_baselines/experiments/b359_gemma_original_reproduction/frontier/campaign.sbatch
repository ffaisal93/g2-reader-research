#!/bin/bash
#SBATCH -J b359-gemma-reproduce
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 02:00:00
#SBATCH --time-min=00:20:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b359_gemma_original_reproduction/logs/campaign-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b359_gemma_original_reproduction/logs/campaign-%j.err
set -euo pipefail
export PROJECT=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
export SCOPE_CONTAINER=/lustre/orion/lrn088/scratch/faisalf/containers/scope_vllm_rocm_readonly_rootfs
export PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false MATCH_FAMILY=gemma4_e4b
export SLURM_ARRAY_JOB_ID=$SLURM_JOB_ID
cd "$PROJECT"
/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -u -B -m systems.b359_gemma_original_reproduction.campaign
