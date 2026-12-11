#!/bin/bash
#SBATCH -J measured-recovery
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:06:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b261_measured_recovery_augmentation/logs/train-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b261_measured_recovery_augmentation/logs/train-%j.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines
export RUNTIME=/tmp/b151_policy_$SLURM_JOB_ID
mkdir -p "$RUNTIME"/{hf,xdg,tmp,triton,torch}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4

models=(Qwen-Qwen3-VL-2B-Instruct Qwen-Qwen3.5-2B)
MODEL=${models[$SLURM_ARRAY_TASK_ID]}
families=(q3 q35);export FAMILY=${families[$SLURM_ARRAY_TASK_ID]}
cp -a "$ROOT/models/$MODEL" "$RUNTIME/model"
cleanup(){ case "$RUNTIME" in /tmp/b151_policy_*) rm -rf -- "$RUNTIME";; esac; }; trap cleanup EXIT
cd "$PROJECT"
srun --kill-on-bad-exit=1 --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$PROJECT/experiments/b261_measured_recovery_augmentation/frontier/collect_worker.sh"
