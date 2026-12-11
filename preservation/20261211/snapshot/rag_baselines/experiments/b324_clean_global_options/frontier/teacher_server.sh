#!/bin/bash
set -euo pipefail

SCRATCH_ROOT=/lustre/orion/lrn088/scratch/faisalf
MODEL=$SCRATCH_ROOT/models/Qwen-Qwen3.5-27B
SIF=$SCRATCH_ROOT/containers/vllm-rocm7.14.1-v0.23.0.sif
LOCAL_ROOT="/tmp/b324_teacher_${SLURM_JOB_ID}_${SLURM_PROCID}"
TASK_CACHE=$LOCAL_ROOT/cache
mkdir -p "$TASK_CACHE/xdg" "$TASK_CACHE/triton" "$TASK_CACHE/hf" \
  "$TASK_CACHE/apptainer" "$LOCAL_ROOT/home" "$LOCAL_ROOT/tmp"

export HIP_VISIBLE_DEVICES=${SLURM_STEP_GPUS:?SLURM_STEP_GPUS is unset}
export APPTAINERENV_HF_HOME=$TASK_CACHE/hf
export APPTAINERENV_HUGGINGFACE_HUB_CACHE=$TASK_CACHE/hf/hub
export APPTAINERENV_TRITON_CACHE_DIR=$TASK_CACHE/triton
export APPTAINERENV_XDG_CACHE_HOME=$TASK_CACHE/xdg
export APPTAINERENV_TMPDIR=$LOCAL_ROOT/tmp
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
export APPTAINERENV_TORCH_HOME=$TASK_CACHE/torch
export APPTAINERENV_TORCH_EXTENSIONS_DIR=$TASK_CACHE/extensions
export APPTAINERENV_PYTORCH_KERNEL_CACHE_PATH=$TASK_CACHE/kernels
export APPTAINERENV_MIOPEN_USER_DB_PATH=$TASK_CACHE/miopen/db
export APPTAINERENV_MIOPEN_CUSTOM_CACHE_DIR=$TASK_CACHE/miopen/cache
export APPTAINERENV_VLLM_NO_USAGE_STATS=1
export APPTAINER_CACHEDIR=$TASK_CACHE/apptainer
export APPTAINER_TMPDIR=$LOCAL_ROOT/tmp

echo "rank=$SLURM_PROCID host=$(hostname -f) port=8000 gpus=$HIP_VISIBLE_DEVICES"
LOCAL_SIF=$LOCAL_ROOT/vllm-rocm.sif
echo "staging container to $LOCAL_SIF"
cp "$SIF" "$LOCAL_SIF"
test "$(stat -c %s "$LOCAL_SIF")" = "$(stat -c %s "$SIF")"
echo "container staging complete"
exec apptainer exec --unsquash --rocm \
  --home "$LOCAL_ROOT/home" \
  --bind "$SCRATCH_ROOT:$SCRATCH_ROOT" \
  "$LOCAL_SIF" vllm serve "$MODEL" \
    --host 0.0.0.0 --port 8000 \
    --served-model-name Qwen3.5-27B \
    --tensor-parallel-size 8 \
    --dtype bfloat16 \
    --enforce-eager \
    --max-model-len 16384 \
    --max-num-seqs 32 \
    --gpu-memory-utilization 0.90 \
    --limit-mm-per-prompt.image 0 \
    --default-chat-template-kwargs '{"enable_thinking": false}'
