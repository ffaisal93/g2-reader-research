#!/bin/bash
set -euo pipefail
source "$RUNTIME/server_env.sh"
start_server
trap stop_server EXIT
export HIP_VISIBLE_DEVICES=${pair_devices%%,*}
"$PY" -u -B -m systems.b336_qwen35_4b_baselines.run "$G2_PHASE" --task "$SLURM_ARRAY_TASK_ID" --worker "$i" --endpoint "$endpoint"
