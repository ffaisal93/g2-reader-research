#!/bin/bash
set -euo pipefail
i=${SLURM_PROCID:-0}
bank=base; if (( i < 4 )); then bank=b47; fi
exec bash "$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/frontier/serve_one_task.sh" \
  visual35base "$RUNTIME/$bank" 8500 "$EXP/logs" "server_${SLURM_JOB_ID}" "$RUNTIME" "$RUNTIME/vllm_sandbox"
