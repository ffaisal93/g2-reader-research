#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-0}
PY=/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python
read -r FAMILY QID < <("$PY" -B -c 'import json,sys;r=json.load(open(sys.argv[1]))[int(sys.argv[2])];print(r["family"],r["id"])' "$PROJECT/experiments/b142_validation_head_selection/SMOKE_CASES.json" "$i")
ids=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0,1}}
export HIP_VISIBLE_DEVICES="$ids"
unset ROCR_VISIBLE_DEVICES
export MIOPEN_USER_DB_PATH="$RUNTIME/miopen_$i/db" MIOPEN_CUSTOM_CACHE_DIR="$RUNTIME/miopen_$i/cache" MIOPEN_FIND_MODE=FAST MIOPEN_FIND_ENFORCE=NONE
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
exec "$PY" -B -m systems.b142_validation_head_selection.runtime --controller-root "$PROJECT/experiments/b142_validation_head_selection" --family "$FAMILY" --model "$RUNTIME/$FAMILY" --gpus "$ids" --shard-index 0 --num-shards 1 --calibration-smoke --question-id "$QID"
