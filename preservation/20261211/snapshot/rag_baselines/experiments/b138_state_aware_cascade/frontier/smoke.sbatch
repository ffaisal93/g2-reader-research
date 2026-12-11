#!/bin/bash
#SBATCH -J state-cascade-smoke
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b138_state_aware_cascade/logs/smoke-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b138_state_aware_cascade/logs/smoke-%j.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf;export PROJECT=$ROOT/rag_baselines
export RUNTIME=/tmp/state_cascade_$SLURM_JOB_ID
mkdir -p "$RUNTIME"/{hf,xdg,tmp,triton,torch}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
for M in Qwen-Qwen3-VL-2B-Instruct Qwen-Qwen3.5-2B google-gemma-4-E4B-it;do cp -a "$ROOT/models/$M" "$RUNTIME/$M";done
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$PROJECT/experiments/b138_state_aware_cascade/frontier/smoke_worker.sh"
