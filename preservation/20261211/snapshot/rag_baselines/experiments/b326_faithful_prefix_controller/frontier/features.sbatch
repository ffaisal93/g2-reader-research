#!/bin/bash
#SBATCH -J faithful-prefix-states
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:08:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b326_faithful_prefix_controller/logs/features-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b326_faithful_prefix_controller/logs/features-%A_%a.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines
export RUNTIME=/tmp/b326_features_$SLURM_JOB_ID
PY=$ROOT/multilingual_uncertainty/.venv/bin/python
families=(q3 q35 gemma4_e4b)
export FAMILY=${families[$((SLURM_ARRAY_TASK_ID/6))]}
export NODE_SHARD=$((SLURM_ARRAY_TASK_ID%6))
mkdir -p "$RUNTIME"/{hf,xdg,tmp,triton,torch}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
cleanup(){
 task_rc=$?;trap - EXIT
 case "$RUNTIME" in /tmp/b326_features_*) rm -rf -- "$RUNTIME";; esac
 "$PY" -B -m systems.b326_faithful_prefix_controller.workflow --once || true
 exit "$task_rc"
};trap cleanup EXIT
case "$FAMILY" in
 q3) MODEL=Qwen-Qwen3-VL-2B-Instruct;;
 q35) MODEL=Qwen-Qwen3.5-2B;;
 gemma4_e4b) MODEL=google-gemma-4-E4B-it;;
esac
cp -a "$ROOT/models/$MODEL" "$RUNTIME/model"
cd "$PROJECT"
srun --kill-on-bad-exit=1 --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$PROJECT/experiments/b326_faithful_prefix_controller/frontier/worker.sh"
