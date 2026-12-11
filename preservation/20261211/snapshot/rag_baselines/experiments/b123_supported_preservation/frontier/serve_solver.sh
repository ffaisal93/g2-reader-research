#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-${SLURM_PROCID:-0}}
cache=$RUNTIME/server_$i
mkdir -p "$cache"/{home,hf,xdg,triton,tmp,apptainer}
export HOME=$cache/home HF_HOME=$cache/hf HUGGINGFACE_HUB_CACHE=$cache/hf/hub
export XDG_CACHE_HOME=$cache/xdg TRITON_CACHE_DIR=$cache/triton TMPDIR=$cache/tmp
export APPTAINER_CACHEDIR=$cache/apptainer APPTAINER_TMPDIR=$cache/tmp VLLM_NO_USAGE_STATS=1
if [ -n "${ROCR_VISIBLE_DEVICES:-}" ]; then export HIP_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES";unset ROCR_VISIBLE_DEVICES;fi
export VLLM_PORT=$((23000+i*100)) MASTER_PORT=$((25000+i*100))
sleep "$((i*2))"
extra=();name=solver
if [ "$BANK" = q3_trained ]; then
  name=b47
  extra=(--enable-lora --max-loras 1 --max-lora-rank 16 --lora-modules "solve=$PROJECT/experiments/b82_modular_agent/adapters/solve")
fi
exec apptainer exec --rocm --home "$cache/home" --bind /lustre/orion/lrn088/scratch/faisalf:/lustre/orion/lrn088/scratch/faisalf --bind "$RUNTIME:$RUNTIME" "$RUNTIME/sandbox" \
  vllm serve "$RUNTIME/model" --host 127.0.0.1 --port "$((8500+i))" --served-model-name "$name" \
  --tensor-parallel-size 1 --dtype float16 --enforce-eager --max-model-len 8192 --max-num-seqs 8 \
  --gpu-memory-utilization 0.88 --limit-mm-per-prompt.image 0 \
  --default-chat-template-kwargs '{"enable_thinking": false}' "${extra[@]}"
