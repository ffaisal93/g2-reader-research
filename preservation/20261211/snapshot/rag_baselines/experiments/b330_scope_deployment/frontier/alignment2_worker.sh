#!/bin/bash
set -euo pipefail
case "${SLURM_LOCALID:-0}" in
 0) export FAMILY_INDEX=0;MODEL=Qwen-Qwen3-VL-2B-Instruct;;
 1) export FAMILY_INDEX=1;MODEL=Qwen-Qwen3.5-2B;;
 2) export FAMILY_INDEX=2 GEMMA_NATIVE_TEMPLATE=0;MODEL=google-gemma-4-E4B-it;;
 3) export FAMILY_INDEX=2 GEMMA_NATIVE_TEMPLATE=1;MODEL=google-gemma-4-E4B-it;;
esac
export MODEL_PATH=/lustre/orion/lrn088/scratch/faisalf/models/$MODEL
source "$RUNTIME/server_env.sh"
start_server
"$PY" -B -m systems.b330_scope_deployment.audit collect --worker "$i" --model "$MODEL_PATH" --endpoint "$endpoint"
stop_server
