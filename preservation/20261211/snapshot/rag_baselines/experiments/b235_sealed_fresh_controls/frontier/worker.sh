#!/bin/bash
set -euo pipefail
export HIP_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
export MIOPEN_USER_DB_PATH=$RUNTIME/miopen_${SLURM_LOCALID}/db MIOPEN_CUSTOM_CACHE_DIR=$RUNTIME/miopen_${SLURM_LOCALID}/cache
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
families=(q3 q35);models=(Qwen-Qwen3-VL-2B-Instruct Qwen-Qwen3.5-2B)
if [[ "$CONTROL_SMOKE" == "1" ]];then fi=$((SLURM_LOCALID/4));shard=$((SLURM_LOCALID%4));total=4;extra=--smoke;else fi=$FI;shard=$((8*BATCH_INDEX+SLURM_LOCALID));total=40;extra="";fi
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -m systems.b235_sealed_fresh_controls.collect --family "${families[$fi]}" --model "$RUNTIME/models/${models[$fi]}" --shard-index "$shard" --num-shards "$total" $extra
