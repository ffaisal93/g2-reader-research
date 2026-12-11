#!/bin/bash
#SBATCH -J broad-controller-data
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-17%18
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b140_broad_coverage_controller/logs/rollout-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b140_broad_coverage_controller/logs/rollout-%A_%a.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines
export RUNTIME=/tmp/b140_$SLURM_JOB_ID
test -f "$PROJECT/experiments/b140_broad_coverage_controller/data/MANIFEST.json"
TASK=$SLURM_ARRAY_TASK_ID
FAMILIES=(q3 q35 gemma4_e4b)
MODELS=(Qwen-Qwen3-VL-2B-Instruct Qwen-Qwen3.5-2B google-gemma-4-E4B-it)
export FAMILY=${FAMILIES[$((TASK/6))]} NODE=$((TASK%6))
export CASCADE_SPLIT=confirmation CASCADE_SHARDS=32
mkdir -p "$RUNTIME"/{hf,xdg,tmp,triton,torch}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
cp -a "$ROOT/models/${MODELS[$((TASK/6))]}" "$RUNTIME/model"
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$PROJECT/experiments/b140_broad_coverage_controller/frontier/rollout_worker.sh"
