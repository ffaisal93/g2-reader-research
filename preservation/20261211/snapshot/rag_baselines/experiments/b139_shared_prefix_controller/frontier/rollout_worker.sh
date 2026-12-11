#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-0}
if [ -n "${ROCR_VISIBLE_DEVICES:-}" ];then export HIP_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES";unset ROCR_VISIBLE_DEVICES;fi
export MIOPEN_USER_DB_PATH="$RUNTIME/miopen_$i/db" MIOPEN_CUSTOM_CACHE_DIR="$RUNTIME/miopen_$i/cache"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
export MIOPEN_FIND_MODE=FAST MIOPEN_FIND_ENFORCE=NONE
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python "$PROJECT/systems/b139_shared_prefix_controller/run.py" --family "$FAMILY" --model "$RUNTIME/model" --split "$CASCADE_SPLIT" --shard-index "$((NODE*8+i))" --num-shards "$CASCADE_SHARDS"
