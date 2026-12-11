#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-0}
export HIP_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
unset ROCR_VISIBLE_DEVICES
export MIOPEN_USER_DB_PATH="$RUNTIME/miopen_$i/db" MIOPEN_CUSTOM_CACHE_DIR="$RUNTIME/miopen_$i/cache" TRITON_CACHE_DIR="$RUNTIME/triton_$i"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$TRITON_CACHE_DIR"
PY=/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python
for SPLIT in fit calibration; do
 "$PY" -m systems.b155_native_early_policy.prefix --family "$FAMILY" --model "$RUNTIME/model" --split "$SPLIT" --shard-index "$((NODE*8+i))" --num-shards "$CASCADE_SHARDS" --work-steal
done
