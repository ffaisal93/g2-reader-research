#!/bin/bash
#SBATCH -J source-policy-cost
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:08:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b293_late_source_comparison/logs/serve-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b293_late_source_comparison/logs/serve-%A_%a.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines
export RUNTIME=/tmp/b293_serving_$SLURM_JOB_ID

mkdir -p "$RUNTIME"/{hf,xdg,tmp,triton,torch}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
cleanup(){ case "$RUNTIME" in /tmp/b293_serving_*) rm -rf -- "$RUNTIME";; esac; }; trap cleanup EXIT
mkdir -p "$RUNTIME/models"
cp -a "$ROOT/models/Qwen-Qwen3-VL-2B-Instruct" "$RUNTIME/models/"
cp -a "$ROOT/models/Qwen-Qwen3.5-2B" "$RUNTIME/models/"
cd "$PROJECT"
srun --kill-on-bad-exit=1 --ntasks=4 --gpus-per-task=2 --cpus-per-task=14 --gpu-bind=closest bash "$PROJECT/experiments/b293_late_source_comparison/frontier/tail_worker.sh"
