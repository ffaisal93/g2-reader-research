#!/bin/bash
set -euo pipefail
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
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -m systems.b178_solver_prefill_value.serve --family "$FAMILY" --model "$RUNTIME/model" --gpus "$ids" --shard-index "$((NODE*4+i))" --num-shards "$CASCADE_SHARDS" --split confirmation --pending-ids "/lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b178_solver_prefill_value/CONFIRMATION_PENDING_WAVE1.json"
