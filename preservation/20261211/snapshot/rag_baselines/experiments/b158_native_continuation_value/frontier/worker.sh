#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-0}
ids=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0,1}}
export HIP_VISIBLE_DEVICES="$ids"
unset ROCR_VISIBLE_DEVICES
export MIOPEN_USER_DB_PATH="$RUNTIME/miopen_$i/db" MIOPEN_CUSTOM_CACHE_DIR="$RUNTIME/miopen_$i/cache"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
# Match native prefix collection. FAST selects a numerically different visual
# convolution backend and changes greedy answers even with identical inputs.
unset MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -m systems.b158_native_continuation_value.collect --family "$FAMILY" --model "$RUNTIME/model" --gpus "$ids" --shard-index "$((NODE*4+i))" --num-shards "$CASCADE_SHARDS"
