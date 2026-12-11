#!/bin/bash
#SBATCH -J discrete-controller-cost
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0
#SBATCH -t 00:06:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b214_calibrated_discrete_controller/logs/smoke-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b214_calibrated_discrete_controller/logs/smoke-%A_%a.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines
export RUNTIME=/tmp/b178_serving_$SLURM_JOB_ID
export SPLIT=calibration SERVE_DEADLINE_UNIX=$(($(date +%s)+480))
MODELS=(Qwen-Qwen3-VL-2B-Instruct Qwen-Qwen3.5-2B)
mkdir -p "$RUNTIME"/{hf,xdg,tmp,triton,torch}
mkdir -p "$RUNTIME/xdg/torch/kernels"
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
mkdir -p "$RUNTIME/models"
for model_name in "${MODELS[@]}";do cp -a "$ROOT/models/$model_name" "$RUNTIME/models/";done
cleanup(){ case "$RUNTIME" in /tmp/b178_serving_*) rm -rf -- "$RUNTIME";; esac; }; trap cleanup EXIT
srun --kill-on-bad-exit=1 --ntasks=4 --gpus-per-task=2 --cpus-per-task=14 --gpu-bind=closest bash "$PROJECT/experiments/b214_calibrated_discrete_controller/frontier/smoke_worker.sh"
