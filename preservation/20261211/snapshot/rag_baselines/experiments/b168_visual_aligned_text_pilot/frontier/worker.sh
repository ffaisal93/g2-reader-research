#!/bin/bash
set -euo pipefail
export HIP_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
export MIOPEN_USER_DB_PATH=$RUNTIME/miopen_${SLURM_LOCALID}/db MIOPEN_CUSTOM_CACHE_DIR=$RUNTIME/miopen_${SLURM_LOCALID}/cache
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -m systems.b168_visual_aligned_text_pilot.run --family "$FAMILY" --model "$RUNTIME/model" --shard-index "$SLURM_LOCALID"
