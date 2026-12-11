#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-0}
export HIP_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
unset ROCR_VISIBLE_DEVICES
export MIOPEN_USER_DB_PATH="$RUNTIME/miopen_$i/db" MIOPEN_CUSTOM_CACHE_DIR="$RUNTIME/miopen_$i/cache" TRITON_CACHE_DIR="$RUNTIME/triton_$i"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$TRITON_CACHE_DIR"
export VARIANT=$((i%4))
unset MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
if ((VARIANT==2));then export MIOPEN_FIND_MODE=FAST MIOPEN_FIND_ENFORCE=NONE;fi
if ((i<4));then export FAMILY=q3 MODEL="$RUNTIME/q3";else export FAMILY=q35 MODEL="$RUNTIME/q35";fi
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -m systems.b158_native_continuation_value.parity_smoke
