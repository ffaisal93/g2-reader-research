#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-${SLURM_PROCID:-0}}
if (( i < 4 )); then role=ground; else role=solve; fi
cache=$RUNTIME/server_$i
mkdir -p "$cache"/{home,hf,xdg,tmp,apptainer}
export HOME=$cache/home HF_HOME=$cache/hf XDG_CACHE_HOME=$cache/xdg TMPDIR=$cache/tmp APPTAINER_CACHEDIR=$cache/apptainer APPTAINER_TMPDIR=$cache/tmp VLLM_NO_USAGE_STATS=1
if [ -n "${ROCR_VISIBLE_DEVICES:-}" ]; then export HIP_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES"; unset ROCR_VISIBLE_DEVICES; fi
exec apptainer exec --rocm --home "$cache/home" --bind /lustre/orion/lrn088/scratch/faisalf:/lustre/orion/lrn088/scratch/faisalf --bind "$RUNTIME:$RUNTIME" "$SANDBOX" \
  vllm serve "$MODEL_ROOT/$role" --host 127.0.0.1 --port "$((PORT_BASE+i))" --served-model-name "$role" --tensor-parallel-size 1 --dtype float16 --enforce-eager --max-model-len 16384 --max-num-seqs 4 --gpu-memory-utilization 0.88 --default-chat-template-kwargs '{"enable_thinking": false}'
