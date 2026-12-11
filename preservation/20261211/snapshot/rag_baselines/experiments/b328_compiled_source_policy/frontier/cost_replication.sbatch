#!/bin/bash
#SBATCH -J compiled-cost-replicate
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b328_compiled_source_policy/logs/replicate-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b328_compiled_source_policy/logs/replicate-%A_%a.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines
export RUNTIME=/tmp/b328_replicate_$SLURM_JOB_ID
PY=$ROOT/multilingual_uncertainty/.venv/bin/python
export FAMILY_INDEX=2
mkdir -p "$RUNTIME"/{hf,xdg,tmp,triton,torch}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
cleanup(){
 task_rc=$?;trap - EXIT
 case "$RUNTIME" in /tmp/b328_replicate_*) rm -rf -- "$RUNTIME";; esac
 "$PY" -B -m systems.b328_compiled_source_policy.replication_workflow --once || true
 exit "$task_rc"
};trap cleanup EXIT
case "$FAMILY_INDEX" in
 0) MODEL=Qwen-Qwen3-VL-2B-Instruct;;
 1) MODEL=Qwen-Qwen3.5-2B;;
 2) MODEL=google-gemma-4-E4B-it;;
esac
cp -a "$ROOT/models/$MODEL" "$RUNTIME/model"
cd "$PROJECT"
srun --kill-on-bad-exit=1 --ntasks=4 --gpus-per-task=2 --cpus-per-task=14 --gpu-bind=closest bash "$PROJECT/experiments/b328_compiled_source_policy/frontier/cost_replication_worker.sh"
