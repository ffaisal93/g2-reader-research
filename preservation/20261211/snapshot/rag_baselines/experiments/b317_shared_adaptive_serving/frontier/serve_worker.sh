#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-0}
export HIP_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0,1}}
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
export MIOPEN_USER_DB_PATH="$RUNTIME/miopen_$i/db" MIOPEN_CUSTOM_CACHE_DIR="$RUNTIME/miopen_$i/cache" TRITON_CACHE_DIR="$RUNTIME/triton_$i" PYTORCH_KERNEL_CACHE_PATH="$RUNTIME/torch_kernels_$i" TORCH_EXTENSIONS_DIR="$RUNTIME/extensions_$i"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$TRITON_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH" "$TORCH_EXTENSIONS_DIR"
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -m systems.b317_shared_adaptive_serving.serve --family "$FAMILY" --model "$RUNTIME/model" --shard-index "$((4*SERVE_NODE_SHARD+i))" --num-shards "$SERVE_TOTAL_SHARDS" --limit "$SERVE_LIMIT" --tag "$SERVE_TAG"
