#!/bin/bash
set -euo pipefail
export SERVE_DEADLINE_UNIX=${SERVE_DEADLINE_UNIX:-$(($(date +%s)+480))}
# Respect the actual allocation after a pending job is shortened for backfill.
if [[ ${SLURM_JOB_END_TIME:-} =~ ^[0-9]+$ ]];then
    safe_end=$((SLURM_JOB_END_TIME-180))
    if ((safe_end<SERVE_DEADLINE_UNIX));then export SERVE_DEADLINE_UNIX=$safe_end;fi
fi
i=${SLURM_LOCALID:-0}
ids=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0,1}}
export HIP_VISIBLE_DEVICES="$ids"
unset ROCR_VISIBLE_DEVICES
export MIOPEN_USER_DB_PATH="$RUNTIME/miopen_$i/db" MIOPEN_CUSTOM_CACHE_DIR="$RUNTIME/miopen_$i/cache"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
# Native cache collection uses the default MIOpen policy. Keep it identical.
unset MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
model_index=$((SLURM_ARRAY_TASK_ID/4));batch_index=$((SLURM_ARRAY_TASK_ID%4));family_names=(q3 q35);model_names=(Qwen-Qwen3-VL-2B-Instruct Qwen-Qwen3.5-2B)
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -m systems.b226_discrete_controller_cost_panel.serve --family "${family_names[$model_index]}" --model "$RUNTIME/models/${model_names[$model_index]}" --gpus "$ids" --shard-index "$((4*batch_index+i))" --num-shards 16 --split calibration --smoke
