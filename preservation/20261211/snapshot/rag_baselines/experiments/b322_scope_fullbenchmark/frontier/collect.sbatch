#!/bin/bash
#SBATCH -J scope-full-suite
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b322_scope_fullbenchmark/logs/collect-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b322_scope_fullbenchmark/logs/collect-%A_%a.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines
export RUNTIME=/tmp/b322_serving_$SLURM_JOB_ID
families=(q3 q35 gemma4_e4b)
if ((SLURM_ARRAY_TASK_ID<100));then
 export FAMILY=${families[$((SLURM_ARRAY_TASK_ID/6))]}
 export SERVE_NODE_SHARD=$((SLURM_ARRAY_TASK_ID%6)) SERVE_TOTAL_SHARDS=24 SERVE_LIMIT=0
else
 export FAMILY=${families[$(((SLURM_ARRAY_TASK_ID-100)/24))]}
 export SERVE_NODE_SHARD=$((((SLURM_ARRAY_TASK_ID-100)%24)/4+6*((SLURM_ARRAY_TASK_ID-100)%4))) SERVE_TOTAL_SHARDS=96 SERVE_LIMIT=0
fi
mkdir -p "$RUNTIME"/{hf,xdg,tmp,triton,torch}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
cleanup(){ task_rc=$?;trap - EXIT;case "$RUNTIME" in /tmp/b322_serving_*) rm -rf -- "$RUNTIME";; esac;exit "$task_rc"; };trap cleanup EXIT
case "$FAMILY" in
 q3) MODEL=Qwen-Qwen3-VL-2B-Instruct;;
 q35) MODEL=Qwen-Qwen3.5-2B;;
 gemma4_e4b) MODEL=google-gemma-4-E4B-it;;
esac
cp -a "$ROOT/models/$MODEL" "$RUNTIME/model"
cd "$PROJECT"
srun --kill-on-bad-exit=1 --ntasks=4 --gpus-per-task=2 --cpus-per-task=14 --gpu-bind=closest bash "$PROJECT/experiments/b322_scope_fullbenchmark/frontier/worker.sh"
