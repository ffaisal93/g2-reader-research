#!/bin/bash
#SBATCH -J b75_q35_smoke4n
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=56
#SBATCH --gpus-per-node=8
#SBATCH --chdir=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
#SBATCH -t 01:00:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/b75_qwen3vl32b_evidence_teacher_v1/logs/smoke4n_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/b75_qwen3vl32b_evidence_teacher_v1/logs/smoke4n_%j.err

set -euo pipefail
PROJECT=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
OUT=$PROJECT/b75_qwen3vl32b_evidence_teacher_v1
mkdir -p "$OUT/logs"
test -s "$OUT/cache/vllm_rocm_0.21.0.sif"
test -d "$PROJECT/models/Qwen-Qwen3.5-27B" || test -d /lustre/orion/lrn088/scratch/faisalf/models/Qwen-Qwen3.5-27B

echo "job_id=$SLURM_JOB_ID"
echo "nodes:"
scontrol show hostnames "$SLURM_JOB_NODELIST"

# One TP8 vLLM server per node gives four independent endpoints, using all
# 32 allocated Frontier GPUs while preserving the already validated layout.
srun --ntasks=4 --ntasks-per-node=1 --cpus-per-task=56 \
  --gpus-per-task=8 --gpu-bind=closest --label \
  --output="$OUT/logs/vllm_server_${SLURM_JOB_ID}_%t.log" \
  /bin/bash "$PROJECT/b75_vllm_serve_tp8.sh" &
SERVERS_STEP_PID=$!
trap 'kill "$SERVERS_STEP_PID" 2>/dev/null || true; wait "$SERVERS_STEP_PID" 2>/dev/null || true' EXIT

# Wait for the local endpoint on all four nodes before testing the prompts.
srun --overlap --ntasks=4 --ntasks-per-node=1 --cpus-per-task=1 bash -lc '
  for attempt in $(seq 1 900); do
    if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "ready host=$(hostname -f) rank=$SLURM_PROCID"
      exit 0
    fi
    sleep 1
  done
  echo "vLLM did not become ready on $(hostname -f)" >&2
  exit 1
'

mapfile -t HOSTS < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
ENDPOINTS="$OUT/logs/vllm_endpoints_${SLURM_JOB_ID}.txt"
: > "$ENDPOINTS"
for host in "${HOSTS[@]}"; do
  printf 'http://%s:8000/v1\n' "$host" >> "$ENDPOINTS"
done
echo "Endpoints saved to $ENDPOINTS"
cat "$ENDPOINTS"

# Run one disjoint shard on each node. The four workers together cover the
# deterministic 25-example smoke set while all 32 allocated GPUs stay active.
srun --overlap --ntasks=4 --ntasks-per-node=1 --cpus-per-task=4 bash -lc '
  PROJECT=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
  export SLURM_ARRAY_TASK_ID=$SLURM_PROCID
  export SMOKE_SHARDS=4
  export VLLM_PORT=8000
  exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python \
    "$PROJECT/b75_vllm_smoke_worker.py"
'

echo "All four smoke shards completed."
