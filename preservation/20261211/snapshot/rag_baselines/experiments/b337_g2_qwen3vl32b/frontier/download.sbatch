#!/bin/bash
#SBATCH -J g2-32b-download
#SBATCH -p service
#SBATCH --qos=develop
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH -t 02:00:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b337_g2_qwen3vl32b/logs/download-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b337_g2_qwen3vl32b/logs/download-%j.err
set -euo pipefail
cd /lustre/orion/lrn088/scratch/faisalf/rag_baselines
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=30 PYTHONDONTWRITEBYTECODE=1
/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -u -B -m systems.b337_g2_qwen3vl32b.download
