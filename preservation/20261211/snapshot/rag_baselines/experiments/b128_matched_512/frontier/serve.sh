#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-${SLURM_PROCID:-0}}
cache=$RUNTIME/server_$i
mkdir -p "$cache"/{home,hf,xdg,triton,tmp,apptainer}
export HF_HOME=$cache/hf HUGGINGFACE_HUB_CACHE=$cache/hf/hub XDG_CACHE_HOME=$cache/xdg
export TRITON_CACHE_DIR=$cache/triton TMPDIR=$cache/tmp APPTAINER_CACHEDIR=$cache/apptainer APPTAINER_TMPDIR=$cache/tmp
export VLLM_NO_USAGE_STATS=1 VLLM_PORT=$((23000+i*100)) MASTER_PORT=$((25000+i*100))
if [ -n "${ROCR_VISIBLE_DEVICES:-}" ];then export HIP_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES";unset ROCR_VISIBLE_DEVICES;fi
sleep "$((i*2))"
exec apptainer exec --rocm --home "$cache/home" --bind /lustre/orion/lrn088/scratch/faisalf:/lustre/orion/lrn088/scratch/faisalf --bind "$RUNTIME:$RUNTIME" "$RUNTIME/sandbox" \
 vllm serve "$RUNTIME/model" --host 127.0.0.1 --port "$((8500+i))" --served-model-name runner \
 --tensor-parallel-size 1 --dtype float16 --enforce-eager --max-model-len 16384 --max-num-seqs 8 \
 --gpu-memory-utilization 0.88 --limit-mm-per-prompt.image 0 --limit-mm-per-prompt.video 0 --default-chat-template-kwargs '{"enable_thinking": false}'
