#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-0}
export HIP_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0,1}}
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
export MIOPEN_USER_DB_PATH="$RUNTIME/miopen_$i/db" MIOPEN_CUSTOM_CACHE_DIR="$RUNTIME/miopen_$i/cache" TRITON_CACHE_DIR="$RUNTIME/triton_$i" PYTORCH_KERNEL_CACHE_PATH="$RUNTIME/torch_kernels_$i" TORCH_EXTENSIONS_DIR="$RUNTIME/extensions_$i"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$TRITON_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH" "$TORCH_EXTENSIONS_DIR"
if ((i==0));then
 FAMILY=q3
 MODEL=Qwen-Qwen3-VL-2B-Instruct
 INDEX=0
 SHARDS=1
else
 FAMILY=q35
 MODEL=Qwen-Qwen3.5-2B
 INDEX=$((i-1))
 SHARDS=3
fi
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -m systems.b293_late_source_comparison.serve --family "$FAMILY" --model "$RUNTIME/models/$MODEL" --shard-index "$INDEX" --num-shards "$SHARDS"
