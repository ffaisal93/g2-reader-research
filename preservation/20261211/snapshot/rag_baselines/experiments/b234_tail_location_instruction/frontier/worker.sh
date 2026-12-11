#!/bin/bash
set -euo pipefail
export HIP_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
export MIOPEN_USER_DB_PATH=$RUNTIME/miopen_${SLURM_LOCALID}/db MIOPEN_CUSTOM_CACHE_DIR=$RUNTIME/miopen_${SLURM_LOCALID}/cache
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
families=(q3 q35);models=(Qwen-Qwen3-VL-2B-Instruct Qwen-Qwen3.5-2B);fi=$((SLURM_LOCALID/4))
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -m systems.b234_tail_location_instruction.run --family "${families[$fi]}" --model "$RUNTIME/models/${models[$fi]}" --shard-index "$((SLURM_LOCALID%4))" --num-shards 4
