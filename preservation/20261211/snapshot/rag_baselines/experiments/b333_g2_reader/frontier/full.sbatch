#!/bin/bash
#SBATCH -J g2-full
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 01:00:00
#SBATCH --time-min=00:20:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b333_g2_reader/logs/full-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b333_g2_reader/logs/full-%A_%a.err
set -euo pipefail
export G2_PHASE=full
export G2_BALANCED_QA=1
export TIKTOKEN_CACHE_DIR=/lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b333_g2_reader/tiktoken_cache
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines
export RUNTIME=$PROJECT/experiments/b333_g2_reader/runtime/full_$SLURM_JOB_ID
export SCOPE_CONTAINER=$ROOT/containers/scope_vllm_rocm_readonly_rootfs
export FAMILY_INDEX=$((SLURM_ARRAY_TASK_ID%3))
mkdir -p "$RUNTIME"/{hf,xdg,config,tmp,torch,triton,apptainer}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg XDG_CONFIG_HOME=$RUNTIME/config TMPDIR=$RUNTIME/tmp TORCH_HOME=$RUNTIME/torch TRITON_CACHE_DIR=$RUNTIME/triton APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PROJECT HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
case "$FAMILY_INDEX" in
 0) MODEL=Qwen-Qwen3-VL-2B-Instruct;;
 1) MODEL=Qwen-Qwen3.5-2B;;
 2) MODEL=google-gemma-4-E4B-it;;
esac
export MODEL_PATH=$ROOT/models/$MODEL
cp "$PROJECT/experiments/b333_g2_reader/frontier/server_env.sh" "$RUNTIME/server_env.sh"
cp "$PROJECT/experiments/b333_g2_reader/frontier/worker.sh" "$RUNTIME/worker.sh"
cd "$PROJECT"
srun --kill-on-bad-exit=1 --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$RUNTIME/worker.sh"
