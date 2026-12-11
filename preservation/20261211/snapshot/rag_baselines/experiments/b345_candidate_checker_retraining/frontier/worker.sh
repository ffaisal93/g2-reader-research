#!/bin/bash
set -euo pipefail
PY=/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python
EXP=$PROJECT/experiments/b345_candidate_checker_retraining
i=${SLURM_LOCALID:-0}
all_devices=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
export HIP_VISIBLE_DEVICES=$all_devices
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
cache=/tmp/critic345_${SLURM_JOB_ID}_${i}
export TMPDIR=$cache/tmp TORCHINDUCTOR_CACHE_DIR=$cache/inductor TRITON_CACHE_DIR=$cache/triton XDG_CONFIG_HOME=$cache/config MIOPEN_USER_DB_PATH=$cache/miopen/db MIOPEN_CUSTOM_CACHE_DIR=$cache/miopen/cache
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$XDG_CONFIG_HOME" "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
case "$PHASE" in
 source_teacher|grade) exec bash "$EXP/frontier/teacher_worker.sh";;
 train) exec "$PY" -u -B -m systems.b345_candidate_checker_retraining.train --family "$CHECKER_KEY" --model "$MODEL_PATH";;
 features) exec "$PY" -u -B -m systems.b345_candidate_checker_retraining.features --family "$CHECKER_KEY" --batch "$BATCH" --batches 4 --worker "$i" --workers 8;;
esac
IFS=',' read -r -a devices <<< "$all_devices"
critic_devices=${devices[0]};generator_devices=${devices[1]}
source "$EXP/frontier/server_env.sh"
start_server
trap stop_server EXIT
export HIP_VISIBLE_DEVICES=$critic_devices
extra=()
if [ "$PHASE" = smoke ];then extra+=(--smoke);fi
"$PY" -u -B -m systems.b345_candidate_checker_retraining.run --family "$CHECKER_KEY" --batch "$BATCH" --worker "$i" --endpoint "$endpoint" "${extra[@]}"
