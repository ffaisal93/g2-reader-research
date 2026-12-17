#!/bin/bash
set -euo pipefail
PY=/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python
EXP=$PROJECT/experiments/b361_matched_all_method_timing
i=${SLURM_LOCALID:-0}
all_devices=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
export HIP_VISIBLE_DEVICES=$all_devices
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
IFS=',' read -r -a devices <<< "$all_devices"
critic_devices=$(IFS=','; echo "${devices[*]:0:SUITE_TP}")
generator_devices=$(IFS=','; echo "${devices[*]:SUITE_TP:SUITE_TP}")
source "$EXP/frontier/server_env.sh"
start_server
trap stop_server EXIT
export HIP_VISIBLE_DEVICES=$critic_devices
extra_args=()
if [ "${TIMING_SMOKE:-0}" = 1 ];then extra_args+=(--max-questions 1);fi
"$PY" -u -B -m systems.b361_matched_all_method_timing.run --family "$SUITE_FAMILY" --batch "$SUITE_BATCH" --worker "$i" --endpoint "$endpoint" "${extra_args[@]}"
