#!/bin/bash
#SBATCH -J confidence-native-timing
#SBATCH -p extended
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-9
#SBATCH -t 00:12:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b147_cached_confidence_adapter/logs/timing-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b147_cached_confidence_adapter/logs/timing-%A_%a.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines
export RUNTIME=/tmp/b147_timing_$SLURM_JOB_ID
TASK=$SLURM_ARRAY_TASK_ID
if ((TASK<2)); then MODEL_INDEX=0;export NODE=$TASK CASCADE_SHARDS=8
elif ((TASK<4)); then MODEL_INDEX=1;export NODE=$((TASK-2)) CASCADE_SHARDS=8
else MODEL_INDEX=2;export NODE=$((TASK-4)) CASCADE_SHARDS=24
fi
FAMILIES=(q3 q35 gemma4_e4b)
MODELS=(Qwen-Qwen3-VL-2B-Instruct Qwen-Qwen3.5-2B google-gemma-4-E4B-it)
export FAMILY=${FAMILIES[$MODEL_INDEX]}
test -f "$PROJECT/experiments/b147_cached_confidence_adapter/frozen/READY.json"
mkdir -p "$RUNTIME"/{hf,xdg,tmp,triton,torch}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
cp -a "$ROOT/models/${MODELS[$MODEL_INDEX]}" "$RUNTIME/model"
srun --kill-on-bad-exit=1 --ntasks=4 --gpus-per-task=2 --cpus-per-task=14 --gpu-bind=closest bash "$PROJECT/experiments/b147_cached_confidence_adapter/frontier/cal_worker.sh"
