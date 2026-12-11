#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-0}
export HIP_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
unset ROCR_VISIBLE_DEVICES
export MIOPEN_USER_DB_PATH=$RUNTIME/miopen_$i/db MIOPEN_CUSTOM_CACHE_DIR=$RUNTIME/miopen_$i/cache TRITON_CACHE_DIR=$RUNTIME/triton_$i
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$TRITON_CACHE_DIR"
unset MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
exec "$PY" -m systems.b230_masked_keep_edit_solver.evaluate --family "$FAMILY" --model "$RUNTIME/model" --adapter "$OUT" --variant "$VARIANT"
