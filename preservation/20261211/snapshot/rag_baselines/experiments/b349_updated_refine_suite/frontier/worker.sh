#!/bin/bash
set -euo pipefail
PY=/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python
EXP=$PROJECT/experiments/b349_updated_refine_suite
i=${SLURM_LOCALID:-0}
all_devices=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
export HIP_VISIBLE_DEVICES=$all_devices
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
cache=/tmp/updated349_${SLURM_JOB_ID}_${i}
export TMPDIR=$cache/tmp TORCHINDUCTOR_CACHE_DIR=$cache/inductor TRITON_CACHE_DIR=$cache/triton XDG_CONFIG_HOME=$cache/config MIOPEN_USER_DB_PATH=$cache/miopen/db MIOPEN_CUSTOM_CACHE_DIR=$cache/miopen/cache
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$XDG_CONFIG_HOME" "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
case "$PHASE" in
 source_teacher|grade) exec bash "$EXP/frontier/teacher_worker.sh";;
 train) exec "$PY" -u -B -m systems.b349_updated_refine_suite.train --family "$CHECKER_KEY" --model "$MODEL_PATH";;
 features) exec "$PY" -u -B -m systems.b349_updated_refine_suite.features --family "$CHECKER_KEY" --batch "$BATCH" --batches "$BATCHES" --worker "$i" --workers "$WORKERS";;
esac
IFS=',' read -r -a devices <<< "$all_devices"
critic_devices=$(IFS=','; echo "${devices[*]:0:SUITE_TP}")
generator_devices=$(IFS=','; echo "${devices[*]:SUITE_TP:SUITE_TP}")
source "$EXP/frontier/server_env.sh"
start_server
trap stop_server EXIT
export HIP_VISIBLE_DEVICES=$critic_devices
question_worker=$i
if [ "${B349_GLOBAL_QUESTION_WORKER:-0}" = 1 ];then question_worker=${SLURM_PROCID:-0};fi
"$PY" -u -B -m systems.b349_updated_refine_suite.run "$PHASE" --family "$BASE_FAMILY" --batch "$BATCH" --batches "$BATCHES" --worker "$question_worker" --workers "$WORKERS" --endpoint "$endpoint"
