#!/bin/bash
#SBATCH -J sealed-controls-check
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0
#SBATCH -t 00:04:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b235_sealed_fresh_controls/logs/run-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b235_sealed_fresh_controls/logs/run-%A_%a.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines RUNTIME=/tmp/b235_controls_$SLURM_JOB_ID
export FI=$((SLURM_ARRAY_TASK_ID/5)) BATCH_INDEX=$((SLURM_ARRAY_TASK_ID%5)) CONTROL_SMOKE=1
models=(Qwen-Qwen3-VL-2B-Instruct Qwen-Qwen3.5-2B)
mkdir -p "$RUNTIME"/{models,hf,xdg,tmp,triton,torch}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
for model in "${models[@]}";do cp -a "$ROOT/models/$model" "$RUNTIME/models/";done
cleanup(){ case "$RUNTIME" in /tmp/b235_controls_*) rm -rf -- "$RUNTIME";; esac; };trap cleanup EXIT
srun --kill-on-bad-exit=1 --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$PROJECT/experiments/b235_sealed_fresh_controls/frontier/worker.sh"
