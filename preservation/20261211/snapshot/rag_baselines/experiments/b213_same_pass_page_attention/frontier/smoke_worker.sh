#!/bin/bash
set -euo pipefail
export HIP_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
i=${SLURM_LOCALID:-0}
export MIOPEN_USER_DB_PATH=$RUNTIME/miopen_$i/db MIOPEN_CUSTOM_CACHE_DIR=$RUNTIME/miopen_$i/cache
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
names=(Qwen-Qwen3-VL-2B-Instruct Qwen-Qwen3.5-2B);families=(q3 q35);f=$((i/4))
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -m systems.b213_same_pass_page_attention.probe --family "${families[$f]}" --model "$RUNTIME/models/${names[$f]}" --shard-index "$((i%4))"
