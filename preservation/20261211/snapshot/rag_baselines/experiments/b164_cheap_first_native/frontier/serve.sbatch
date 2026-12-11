#!/bin/bash
#SBATCH -J cheap-first-serving
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-19
#SBATCH -t 00:12:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b164_cheap_first_native/logs/serve-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b164_cheap_first_native/logs/serve-%A_%a.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines
export RUNTIME=/tmp/b164_serving_$SLURM_JOB_ID
TASK=$SLURM_ARRAY_TASK_ID
if ((TASK<6)); then MODEL_INDEX=0;export NODE=$TASK CASCADE_SHARDS=24
elif ((TASK<12)); then MODEL_INDEX=1;export NODE=$((TASK-6)) CASCADE_SHARDS=24
else MODEL_INDEX=2;export NODE=$((TASK-12)) CASCADE_SHARDS=32
fi
FAMILIES=(q3 q35 gemma4_e4b)
MODELS=(Qwen-Qwen3-VL-2B-Instruct Qwen-Qwen3.5-2B google-gemma-4-E4B-it)
export FAMILY=${FAMILIES[$MODEL_INDEX]}
export SPLIT=calibration SERVE_DEADLINE_UNIX=$(($(date +%s)+480))
if [[ "$SPLIT" == confirmation ]];then test -f "$PROJECT/experiments/b164_cheap_first_native/frozen/FINAL_FREEZE.json";fi
mkdir -p "$RUNTIME"/{hf,xdg,tmp,triton,torch}
mkdir -p "$RUNTIME/xdg/torch/kernels"
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
cp -a "$ROOT/models/${MODELS[$MODEL_INDEX]}" "$RUNTIME/model"
cleanup(){ case "$RUNTIME" in /tmp/b164_serving_*) rm -rf -- "$RUNTIME";; esac; }; trap cleanup EXIT
srun --kill-on-bad-exit=1 --ntasks=4 --gpus-per-task=2 --cpus-per-task=14 --gpu-bind=closest bash "$PROJECT/experiments/b164_cheap_first_native/frontier/serve_worker.sh"
