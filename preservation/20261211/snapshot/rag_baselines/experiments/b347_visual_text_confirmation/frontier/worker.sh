#!/bin/bash
set -euo pipefail
PY=/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python
EXP=$PROJECT/experiments/b347_visual_text_confirmation
i=${SLURM_LOCALID:-0}
all_devices=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
export HIP_VISIBLE_DEVICES=$all_devices
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
cache=/tmp/confirm347_${SLURM_JOB_ID}_${i}
export TMPDIR=$cache/tmp TORCHINDUCTOR_CACHE_DIR=$cache/inductor TRITON_CACHE_DIR=$cache/triton XDG_CONFIG_HOME=$cache/config MIOPEN_USER_DB_PATH=$cache/miopen/db MIOPEN_CUSTOM_CACHE_DIR=$cache/miopen/cache
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$XDG_CONFIG_HOME" "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
if [ "$PHASE" = score ];then
 extra=()
 if [ "${HELPER:-0}" = 1 ];then extra+=(--helper);fi
 exec "$PY" -u -B -m systems.b347_visual_text_confirmation.run score --family "$BASE_FAMILY" --batch "$BATCH" --worker "$i" "${extra[@]}"
elif [ "$PHASE" = grade ];then
 exec bash "$EXP/frontier/teacher_worker.sh"
fi
generator_devices=$all_devices
source "$EXP/frontier/server_env.sh"
start_server
trap stop_server EXIT
"$PY" -u -B -m systems.b347_visual_text_confirmation.run generate --family "$BASE_FAMILY" --worker "$i" --endpoint "$endpoint"
