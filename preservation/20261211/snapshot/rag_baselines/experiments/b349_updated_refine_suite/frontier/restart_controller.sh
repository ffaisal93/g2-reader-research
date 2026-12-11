#!/bin/bash
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
controller_pid=$(/usr/bin/python3 -c 'import json;print(json.load(open("/lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b349_updated_refine_suite/CONTROLLER.json"))["pid"])')
args=$(ps -p "$controller_pid" -o args= || true)
if [[ "$args" == *"systems.b349_updated_refine_suite.workflow"* || "$args" == *"systems.b349_updated_refine_suite.controller_entry"* ]]; then
 kill -TERM "$controller_pid"
 for attempt in $(seq 1 20); do
  if ! kill -0 "$controller_pid" 2>/dev/null; then break; fi
  sleep 1
 done
fi
cd "$ROOT"
nohup env PYTHONPATH="$ROOT" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -u -B -m systems.b349_updated_refine_suite.controller_entry >> "$ROOT/experiments/b349_updated_refine_suite/logs/controller-resume-20261204.log" 2>&1 < /dev/null &
echo "$!"
