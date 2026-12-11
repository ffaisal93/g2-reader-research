#!/bin/bash
set -euo pipefail
export FAMILY_INDEX=1 MODEL_PATH=/lustre/orion/lrn088/scratch/faisalf/models/Qwen-Qwen3.5-2B
source "$RUNTIME/server_env.sh"
start_server
"$PY" -B -m systems.b330_scope_deployment.audit collect --worker "$i" --family q35 --fixture-shard "$i" --output-name "q35_shard$i" --model "$MODEL_PATH" --endpoint "$endpoint"
stop_server
