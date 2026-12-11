#!/bin/bash
set -euo pipefail
export HIP_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
export MIOPEN_USER_DB_PATH=$RUNTIME/miopen_${SLURM_LOCALID}/db MIOPEN_CUSTOM_CACHE_DIR=$RUNTIME/miopen_${SLURM_LOCALID}/cache
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
names=(Qwen-Qwen3-VL-2B-Instruct Qwen-Qwen3.5-2B google-gemma-4-E4B-it)
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -m systems.b223_identity_search_calibration.run --family "$FAMILY" --model "$RUNTIME/models/${names[$FI]}" --shard-index "$((8*BATCH_INDEX+SLURM_LOCALID))" --num-shards 16
