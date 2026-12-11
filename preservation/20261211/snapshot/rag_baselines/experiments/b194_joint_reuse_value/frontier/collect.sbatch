#!/bin/bash
#SBATCH -J reuse-joint-value
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:12:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b194_joint_reuse_value/logs/run-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b194_joint_reuse_value/logs/run-%A_%a.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines RUNTIME=/tmp/b194_cache_$SLURM_JOB_ID
families=(q3 q35 gemma4_e4b)
models=(Qwen-Qwen3-VL-2B-Instruct Qwen-Qwen3.5-2B google-gemma-4-E4B-it)
if ((SLURM_ARRAY_TASK_ID<4));then MODEL_INDEX=0;export NODE=$SLURM_ARRAY_TASK_ID SHARDS=32;else MODEL_INDEX=1;export NODE=$((SLURM_ARRAY_TASK_ID-4)) SHARDS=16;fi
export FAMILY=${families[$MODEL_INDEX]} MODEL_NAME=${models[$MODEL_INDEX]}
mkdir -p "$RUNTIME"/{models,hf,xdg,tmp,triton,torch} "$RUNTIME/xdg/torch/kernels"
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 GLOO_SOCKET_IFNAME=lo
cp -a "$ROOT/models/$MODEL_NAME" "$RUNTIME/models/"
cleanup(){ case "$RUNTIME" in /tmp/b194_cache_*) rm -rf -- "$RUNTIME";; esac; };trap cleanup EXIT

srun --kill-on-bad-exit=1 --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$PROJECT/experiments/b194_joint_reuse_value/frontier/worker.sh"
