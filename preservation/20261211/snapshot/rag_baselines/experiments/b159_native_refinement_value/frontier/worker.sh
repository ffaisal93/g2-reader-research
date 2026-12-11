#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-0}
export HIP_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
export MIOPEN_USER_DB_PATH="$RUNTIME/miopen_$i/db" MIOPEN_CUSTOM_CACHE_DIR="$RUNTIME/miopen_$i/cache" TRITON_CACHE_DIR="$RUNTIME/triton_$i"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$TRITON_CACHE_DIR"
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -m systems.b159_native_refinement_value.collect --family "$FAMILY" --model "$RUNTIME/model" --shard-index "$((NODE*8+i))" --num-shards "$VALUE_SHARDS"
