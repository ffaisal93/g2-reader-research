#!/bin/bash
#SBATCH -J model-conditioned-page-heads
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:06:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b212_model_conditioned_page_heads/logs/train-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b212_model_conditioned_page_heads/logs/train-%j.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines RUNTIME=/tmp/b157_shared_encoder_$SLURM_JOB_ID
mkdir -p "$RUNTIME"/{hf,xdg,tmp,triton,torch}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export MASTER_ADDR=127.0.0.1 MASTER_PORT=$((20000+SLURM_JOB_ID%20000)) NCCL_SOCKET_IFNAME=lo
cp -a "$ROOT/models/answerdotai-ModernBERT-base" "$RUNTIME/model"
srun --kill-on-bad-exit=1 --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$PROJECT/experiments/b212_model_conditioned_page_heads/frontier/worker.sh"

case "$RUNTIME" in /tmp/b157_shared_encoder_*) rm -rf -- "$RUNTIME";; esac
