#!/bin/bash
set -euo pipefail
source "$RUNTIME/server_env.sh"
if "$PY" -B -m systems.b330_scope_deployment.collect done --task "$SLURM_ARRAY_TASK_ID" --worker "$i";then exit 0;fi
native(){
 export HIP_VISIBLE_DEVICES=$pair_devices
 "$PY" -B -m systems.b330_scope_deployment.collect collect --task "$SLURM_ARRAY_TASK_ID" --worker "$i" --backend native --model "$MODEL_PATH"
}
split(){
 start_server
 export HIP_VISIBLE_DEVICES=${pair_devices%%,*}
 "$PY" -B -m systems.b330_scope_deployment.collect collect --task "$SLURM_ARRAY_TASK_ID" --worker "$i" --backend split --model "$MODEL_PATH" --endpoint "$endpoint"
 stop_server
}
if [ $((i%2)) -eq 0 ];then native;split;else split;native;fi
