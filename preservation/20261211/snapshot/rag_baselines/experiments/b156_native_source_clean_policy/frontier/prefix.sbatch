#!/bin/bash
#SBATCH -J native-policy-prefix
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-14
#SBATCH -t 00:12:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b156_native_source_clean_policy/logs/prefix-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b156_native_source_clean_policy/logs/prefix-%A_%a.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines
export RUNTIME=/tmp/b156_prefix_$SLURM_JOB_ID
TASK=$SLURM_ARRAY_TASK_ID
export PREFIX_DEADLINE_UNIX=$(( $(date +%s) + 9*60 ))
MODEL_INDEX=$((TASK/5))
export NODE=$((TASK%5)) CASCADE_SHARDS=40
FAMILIES=(q3 q35 gemma4_e4b)
MODELS=(Qwen-Qwen3-VL-2B-Instruct Qwen-Qwen3.5-2B google-gemma-4-E4B-it)
export FAMILY=${FAMILIES[$MODEL_INDEX]}
test -f "$PROJECT/experiments/b156_native_source_clean_policy/splits/calibration/INGESTION_READY.json"
mkdir -p "$RUNTIME"/{hf,xdg,tmp,triton,torch}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
cp -a "$ROOT/models/${MODELS[$MODEL_INDEX]}" "$RUNTIME/model"
srun --kill-on-bad-exit=1 --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$PROJECT/experiments/b156_native_source_clean_policy/frontier/prefix_worker.sh"
