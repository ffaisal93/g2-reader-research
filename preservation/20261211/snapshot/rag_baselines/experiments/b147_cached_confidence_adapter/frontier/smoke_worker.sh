#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-0}
export HIP_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
unset ROCR_VISIBLE_DEVICES
export MIOPEN_USER_DB_PATH="$RUNTIME/miopen_$i/db" MIOPEN_CUSTOM_CACHE_DIR="$RUNTIME/miopen_$i/cache" TRITON_CACHE_DIR="$RUNTIME/triton_$i"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$TRITON_CACHE_DIR"
FAMILIES=(q3 q35 gemma4_e4b q3 q35 gemma4_e4b q35 gemma4_e4b)
if [[ "${SMOKE_QWEN_ONLY:-0}" == 1 ]]; then FAMILIES=(q3 q35 q3 q35 q3 q35 q3 q35); fi
f=${FAMILIES[$i]}
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -m systems.b147_cached_confidence_adapter.smoke --family "$f" --model "$RUNTIME/$f" --index "$i"
