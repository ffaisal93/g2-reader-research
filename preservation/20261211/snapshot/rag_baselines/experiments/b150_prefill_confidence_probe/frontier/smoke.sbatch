#!/bin/bash
#SBATCH -J prefill-confidence-diagnostic
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:06:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b150_prefill_confidence_probe/logs/smoke-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b150_prefill_confidence_probe/logs/smoke-%j.err
set -euo pipefail
export PROJECT=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
export RUNTIME=/tmp/b150_prefill_$SLURM_JOB_ID
mkdir -p "$RUNTIME"/{hf,xdg,tmp,triton,torch}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
ROOT=/lustre/orion/lrn088/scratch/faisalf
cp -a "$ROOT/models/Qwen-Qwen3-VL-2B-Instruct" "$RUNTIME/q3"
cp -a "$ROOT/models/Qwen-Qwen3.5-2B" "$RUNTIME/q35"
cp -a "$ROOT/models/google-gemma-4-E4B-it" "$RUNTIME/gemma4_e4b"
srun --kill-on-bad-exit=1 --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$PROJECT/experiments/b150_prefill_confidence_probe/frontier/worker.sh"
