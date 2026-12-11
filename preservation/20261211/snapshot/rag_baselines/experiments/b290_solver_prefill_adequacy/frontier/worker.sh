#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-0}
export PYTORCH_KERNEL_CACHE_PATH="$RUNTIME/torch_kernels_$i" TORCH_EXTENSIONS_DIR="$RUNTIME/extensions_$i"
mkdir -p "$PYTORCH_KERNEL_CACHE_PATH" "$TORCH_EXTENSIONS_DIR"
export HIP_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
export MIOPEN_USER_DB_PATH="$RUNTIME/miopen_$i/db" MIOPEN_CUSTOM_CACHE_DIR="$RUNTIME/miopen_$i/cache" TRITON_CACHE_DIR="$RUNTIME/triton_$i"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$TRITON_CACHE_DIR"
if test "$i" -lt 4; then FAMILY=q3; MODEL="$RUNTIME/q3"; SHARD=$i; else FAMILY=q35; MODEL="$RUNTIME/q35"; SHARD=$((i-4)); fi
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -m systems.b290_solver_prefill_adequacy.collect collect --family "$FAMILY" --model "$MODEL" --shard-index "$SHARD" --num-shards 4
