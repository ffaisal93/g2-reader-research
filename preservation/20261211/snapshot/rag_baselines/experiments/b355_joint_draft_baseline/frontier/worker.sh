#!/bin/bash
set -euo pipefail
export HIP_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
export SLURM_ARRAY_JOB_ID=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}
export SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
generator_devices=$HIP_VISIBLE_DEVICES
source "$PROJECT/experiments/b355_joint_draft_baseline/frontier/server_env.sh"
start_server
trap stop_server EXIT
"$PY" -u -B -m systems.b355_joint_draft_baseline.run full --family "$BASE_FAMILY" --endpoint "$endpoint"
