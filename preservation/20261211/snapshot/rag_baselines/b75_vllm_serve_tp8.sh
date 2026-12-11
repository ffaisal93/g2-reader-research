#!/bin/bash
set -euo pipefail

PROJECT=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
OUT=$PROJECT/b75_qwen3vl32b_evidence_teacher_v1
SCRATCH_ROOT=/lustre/orion/lrn088/scratch/faisalf
MODEL=/lustre/orion/lrn088/scratch/faisalf/models/Qwen-Qwen3.5-27B
SIF=/lustre/orion/lrn088/scratch/faisalf/containers/vllm-rocm7.14.1-v0.23.0.sif
LOCAL_ROOT="/tmp/b75_${SLURM_JOB_ID}_${SLURM_PROCID}"
TASK_CACHE="$LOCAL_ROOT/cache"
mkdir -p "$TASK_CACHE/xdg" "$TASK_CACHE/triton" "$TASK_CACHE/hf" \
  "$TASK_CACHE/apptainer" "$LOCAL_ROOT/home" "$LOCAL_ROOT/tmp"

export HIP_VISIBLE_DEVICES=${SLURM_STEP_GPUS:?SLURM_STEP_GPUS is unset}
PORT=8000
echo "rank=$SLURM_PROCID host=$(hostname -f) port=$PORT gpus=$HIP_VISIBLE_DEVICES"

export APPTAINERENV_HF_HOME="$TASK_CACHE/hf"
export APPTAINERENV_HUGGINGFACE_HUB_CACHE="$TASK_CACHE/hf/hub"
export APPTAINERENV_TRITON_CACHE_DIR="$TASK_CACHE/triton"
export APPTAINERENV_XDG_CACHE_HOME="$TASK_CACHE/xdg"
export APPTAINERENV_TMPDIR="$LOCAL_ROOT/tmp"
export APPTAINERENV_VLLM_NO_USAGE_STATS=1
export APPTAINER_CACHEDIR="$TASK_CACHE/apptainer"
export APPTAINER_TMPDIR="$LOCAL_ROOT/tmp"

exec apptainer exec --rocm --writable-tmpfs \
  --home "$LOCAL_ROOT/home" \
  --bind "$SCRATCH_ROOT:$SCRATCH_ROOT" \
  "$SIF" vllm serve "$MODEL" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --served-model-name Qwen3.5-27B \
    --tensor-parallel-size 8 \
    --dtype bfloat16 \
    --enforce-eager \
    --max-model-len 16384 \
    --max-num-seqs 8 \
    --gpu-memory-utilization 0.90 \
    --limit-mm-per-prompt.image 5 \
    --default-chat-template-kwargs '{"enable_thinking": false}'
