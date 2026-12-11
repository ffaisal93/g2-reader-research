#!/bin/bash
set -euo pipefail

export HIP_VISIBLE_DEVICES=${SLURM_STEP_GPUS:?SLURM_STEP_GPUS is unset}
echo "vLLM worker host=$(hostname -f) step_gpus=$HIP_VISIBLE_DEVICES port=$PORT"

exec apptainer exec \
  --home "$OUT/home/smoke1g_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}:/work/home" \
  --bind "$MODEL:/model:ro,$OUT:/work" \
  --env HF_HOME=/work/cache/hf \
  --env HUGGINGFACE_HUB_CACHE=/work/cache/hf/hub \
  --env TRITON_CACHE_DIR="/work/cache/smoke1g_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}/triton" \
  --env XDG_CACHE_HOME="/work/cache/smoke1g_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}/xdg" \
  --env TMPDIR="/work/tmp/smoke1g_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" \
  "$SIF" vllm serve /model \
    --host 0.0.0.0 --port "$PORT" \
    --served-model-name Qwen3.5-27B \
    --tensor-parallel-size 1 --dtype bfloat16 \
    --max-model-len 12288 --max-num-seqs 1 \
    --gpu-memory-utilization 0.98 --enforce-eager \
    --limit-mm-per-prompt.image 5 \
    --default-chat-template-kwargs '{"enable_thinking": false}'
