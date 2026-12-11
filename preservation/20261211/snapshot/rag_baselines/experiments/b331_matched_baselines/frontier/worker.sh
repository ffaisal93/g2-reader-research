#!/bin/bash
set -euo pipefail
source "$RUNTIME/server_env.sh"
start_server
export HIP_VISIBLE_DEVICES=${pair_devices%%,*}
extra=()
if [ "${BASELINE_SMOKE:-0}" -eq 1 ]; then extra+=(--smoke); fi
"$PY" -B -m systems.b331_matched_baselines.run collect --task "$SLURM_ARRAY_TASK_ID" --worker "$i" --endpoint "$endpoint" "${extra[@]}"
stop_server
