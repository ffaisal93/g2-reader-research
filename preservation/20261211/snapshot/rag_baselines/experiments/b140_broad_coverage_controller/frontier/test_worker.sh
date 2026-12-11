#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-0}
if [ -n "${ROCR_VISIBLE_DEVICES:-}" ];then export HIP_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES";unset ROCR_VISIBLE_DEVICES;fi
export MIOPEN_USER_DB_PATH="$RUNTIME/miopen_$i/db" MIOPEN_CUSTOM_CACHE_DIR="$RUNTIME/miopen_$i/cache"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
export MIOPEN_FIND_MODE=FAST MIOPEN_FIND_ENFORCE=NONE
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -m systems.b139_shared_prefix_controller.transfer --family "$FAMILY" --model "$RUNTIME/model" --shard-index "$((NODE*8+i))" --num-shards 32 --head-root "$PROJECT/experiments/b140_broad_coverage_controller" --output "$PROJECT/experiments/b140_broad_coverage_controller/confirmation" --skip-direct-control
