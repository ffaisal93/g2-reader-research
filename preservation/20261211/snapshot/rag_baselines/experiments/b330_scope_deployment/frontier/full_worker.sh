#!/bin/bash
set -euo pipefail
source "$RUNTIME/server_env.sh"
start_server
export HIP_VISIBLE_DEVICES=${pair_devices%%,*}
"$PY" -B -m systems.b330_scope_deployment.full collect --task "$SLURM_ARRAY_TASK_ID" --worker "$i" --model "$MODEL_PATH" --endpoint "$endpoint"
stop_server
