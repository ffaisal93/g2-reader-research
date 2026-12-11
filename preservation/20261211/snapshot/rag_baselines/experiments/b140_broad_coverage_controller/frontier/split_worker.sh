#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-0}
if [ -n "${ROCR_VISIBLE_DEVICES:-}" ];then export HIP_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES";unset ROCR_VISIBLE_DEVICES;fi
export MIOPEN_USER_DB_PATH="$RUNTIME/miopen_$i/db" MIOPEN_CUSTOM_CACHE_DIR="$RUNTIME/miopen_$i/cache"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
export MIOPEN_FIND_MODE=FAST MIOPEN_FIND_ENFORCE=NONE
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python "$PROJECT/systems/b140_broad_coverage_controller/rollout.py" --family "$FAMILY" --model "$RUNTIME/model" --shard-index "$((24+(NODE%3)*8+(NODE/3)*48+i))" --num-shards 96
