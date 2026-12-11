#!/bin/bash
#SBATCH -J masked-keep-edit
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-3
#SBATCH -t 00:06:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b230_masked_keep_edit_solver/logs/train-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b230_masked_keep_edit_solver/logs/train-%A_%a.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines
export EXP=$PROJECT/experiments/b230_masked_keep_edit_solver
export RUNTIME=/tmp/b200_comparison_$SLURM_JOB_ID
FAMILIES=(q3 q35);TRAIN_FAMILIES=(qwen3 qwen35);MODELS=(Qwen-Qwen3-VL-2B-Instruct Qwen-Qwen3.5-2B)
fi=$((SLURM_ARRAY_TASK_ID/2)); variants=(masked normalized); export VARIANT=${variants[$((SLURM_ARRAY_TASK_ID%2))]}
export FAMILY=${FAMILIES[$fi]} TRAIN_FAMILY=${TRAIN_FAMILIES[$fi]}
export OUT=$EXP/adapters/$FAMILY/$VARIANT
export EXTRA_LOSS_ARGS=""
if [[ "$VARIANT" == "normalized" ]];then export EXTRA_LOSS_ARGS=--balance-revision;fi
mkdir -p "$OUT" "$RUNTIME"/{hf,xdg,tmp,triton,torch}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
cp -a "$ROOT/models/${MODELS[$fi]}" "$RUNTIME/model"
export PY=$ROOT/multilingual_uncertainty/.venv/bin/python
cleanup(){ case "$RUNTIME" in /tmp/b200_comparison_*) rm -rf -- "$RUNTIME";; esac; };trap cleanup EXIT
if ! test -f "$OUT/TRAINING_COMPLETE.json";then
 srun --kill-on-bad-exit=1 --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash -c '
  set -euo pipefail
  export HIP_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}
  unset ROCR_VISIBLE_DEVICES
  export MIOPEN_USER_DB_PATH=$RUNTIME/miopen_train/db MIOPEN_CUSTOM_CACHE_DIR=$RUNTIME/miopen_train/cache
  mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
  unset MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
  "$PY" -m accelerate.commands.launch --multi_gpu --num_processes 8 --mixed_precision bf16 --dynamo_backend no --main_process_port "$((22000+SLURM_JOB_ID%10000))" --module systems.b230_masked_keep_edit_solver.train --family "$TRAIN_FAMILY" --model "$RUNTIME/model" --train "$EXP/data/${FAMILY}.jsonl" --output "$OUT" --epochs 1 --learning-rate 5e-5 --warmup-ratio .05 --cutoff 4096 --seed 228 ${EXTRA_LOSS_ARGS:-} --rank 16
 '
fi
test -f "$OUT/TRAINING_COMPLETE.json"
srun --kill-on-bad-exit=1 --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$EXP/frontier/eval_worker.sh"
