#!/bin/bash
set -euo pipefail
ROLES=(direct search locate ground solve)
i=${SLURM_LOCALID:-${SLURM_PROCID:-0}}
role=${ROLES[$i]}
sleep $((i*2))
cache=$RUNTIME/server_$role
mkdir -p "$cache"/{home,hf,xdg,triton,tmp,apptainer}
export HOME=$cache/home HF_HOME=$cache/hf XDG_CACHE_HOME=$cache/xdg TRITON_CACHE_DIR=$cache/triton TMPDIR=$cache/tmp
export APPTAINER_CACHEDIR=$cache/apptainer APPTAINER_TMPDIR=$cache/tmp VLLM_NO_USAGE_STATS=1
if [[ -n "${ROCR_VISIBLE_DEVICES:-}" ]]; then export HIP_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES; unset ROCR_VISIBLE_DEVICES; fi
exec apptainer exec --rocm --home "$cache/home" \
  --bind /lustre/orion/lrn088/scratch/faisalf:/lustre/orion/lrn088/scratch/faisalf --bind "$RUNTIME:$RUNTIME" \
  "$SANDBOX" vllm serve "$RUNTIME/models/$role" --host 127.0.0.1 --port "$((PORT_BASE+i))" \
  --served-model-name "$role" --tensor-parallel-size 1 --dtype float16 --enforce-eager \
  --max-model-len 8192 --max-num-seqs 4 --gpu-memory-utilization 0.88 \
  --limit-mm-per-prompt.image 5 --default-chat-template-kwargs '{"enable_thinking": false}' \
  > "$LOG_ROOT/${LOG_PREFIX}_${role}.log" 2>&1
