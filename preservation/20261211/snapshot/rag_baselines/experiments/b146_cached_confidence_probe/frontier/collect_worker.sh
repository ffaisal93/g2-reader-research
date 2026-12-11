#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-0}
export HIP_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
unset ROCR_VISIBLE_DEVICES
export MIOPEN_USER_DB_PATH="$RUNTIME/miopen_$i/db" MIOPEN_CUSTOM_CACHE_DIR="$RUNTIME/miopen_$i/cache" TRITON_CACHE_DIR="$RUNTIME/triton_$i"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$TRITON_CACHE_DIR"
FAMILIES=(q3 q35 gemma4_e4b)
f=${FAMILIES[$((SLURM_ARRAY_TASK_ID / 5))]}
shard=$(( (SLURM_ARRAY_TASK_ID % 5) * 8 + i ))
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -m systems.b146_cached_confidence_probe.collect --family "$f" --model "$RUNTIME/$f" --shard-index "$shard" --num-shards 40
