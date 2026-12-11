#!/bin/bash
set -euo pipefail
if [[ ${SLURM_JOB_END_TIME:-} =~ ^[0-9]+$ ]];then
    safe_end=$((SLURM_JOB_END_TIME-75))
    if ((safe_end<COLLECT_DEADLINE_UNIX));then export COLLECT_DEADLINE_UNIX=$safe_end;fi
fi
export HIP_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
export MIOPEN_USER_DB_PATH=$RUNTIME/miopen_${SLURM_LOCALID}/db MIOPEN_CUSTOM_CACHE_DIR=$RUNTIME/miopen_${SLURM_LOCALID}/cache
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -m systems.b164_cheap_first_native.collect --family "$FAMILY" --model "$RUNTIME/model" --shard-index "$SLURM_LOCALID"
