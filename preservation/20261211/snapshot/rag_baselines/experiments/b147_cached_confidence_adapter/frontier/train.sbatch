#!/bin/bash
#SBATCH -J confidence-lora
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:30:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b147_cached_confidence_adapter/logs/train-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b147_cached_confidence_adapter/logs/train-%j.err
set -euo pipefail
export PROJECT=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
export RUNTIME=/tmp/b147_train_$SLURM_JOB_ID
mkdir -p "$RUNTIME"/{hf,xdg,tmp,triton,torch}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch
export PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export MASTER_ADDR=127.0.0.1 MASTER_PORT=$((20000+SLURM_JOB_ID%20000))
export NCCL_SOCKET_IFNAME=lo
case "$FAMILY" in
 q3) MODEL=Qwen-Qwen3-VL-2B-Instruct;;
 q35) MODEL=Qwen-Qwen3.5-2B;;
 gemma4_e4b) MODEL=google-gemma-4-E4B-it;;
 *) exit 2;;
esac
cp -a "/lustre/orion/lrn088/scratch/faisalf/models/$MODEL" "$RUNTIME/model"
cd "$PROJECT"
srun --kill-on-bad-exit=1 --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$PROJECT/experiments/b147_cached_confidence_adapter/frontier/train_worker.sh" --max-steps 2 --output-tag smoke
srun --kill-on-bad-exit=1 --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$PROJECT/experiments/b147_cached_confidence_adapter/frontier/train_worker.sh"
