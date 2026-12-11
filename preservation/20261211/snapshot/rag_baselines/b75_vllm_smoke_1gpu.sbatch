#!/bin/bash
#SBATCH -J b75_q35_smoke1g
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --array=0-3%4
#SBATCH --chdir=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
#SBATCH -t 01:00:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/b75_qwen3vl32b_evidence_teacher_v1/logs/smoke1g_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/b75_qwen3vl32b_evidence_teacher_v1/logs/smoke1g_%A_%a.err

set -euo pipefail
PROJECT=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
OUT=$PROJECT/b75_qwen3vl32b_evidence_teacher_v1
MODEL=/lustre/orion/lrn088/scratch/faisalf/models/Qwen-Qwen3.5-27B
SIF=$OUT/cache/vllm_rocm_0.21.0.sif
PORT=$((8000 + SLURM_ARRAY_TASK_ID))
TASK_CACHE=$OUT/cache/smoke1g_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
mkdir -p "$OUT/logs" "$OUT/home/smoke1g_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" \
  "$TASK_CACHE/xdg" "$TASK_CACHE/triton" "$OUT/cache/hf" \
  "$OUT/tmp/smoke1g_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
test -s "$SIF"
test -s "$MODEL/model.safetensors.index.json"

echo "job_id=$SLURM_JOB_ID array_task=$SLURM_ARRAY_TASK_ID host=$(hostname -f) gpu_ids=${SLURM_JOB_GPUS:-unknown} port=$PORT"
echo "model=$MODEL"
export PORT OUT MODEL SIF TASK_CACHE

# Use a single Frontier GCD per independent shard. Keep the context and
# concurrency bounded because this BF16 checkpoint is close to device capacity.
srun --ntasks=1 --gpus-per-task=1 --cpus-per-task=12 --gpu-bind=closest \
  "$PROJECT/b75_vllm_serve_1gpu.sh" \
  > "$OUT/logs/vllm_server_smoke1g_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true' EXIT

ready=0
for attempt in $(seq 1 900); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "vLLM exited before ready"
    tail -150 "$OUT/logs/vllm_server_smoke1g_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" || true
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 1
done
if [ "$ready" -ne 1 ]; then
  echo "vLLM did not become ready within 15 minutes"
  tail -150 "$OUT/logs/vllm_server_smoke1g_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" || true
  exit 1
fi

export SLURM_ARRAY_TASK_ID VLLM_PORT=$PORT SMOKE_SHARDS=4
/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python \
  "$PROJECT/b75_vllm_smoke_worker.py"

echo "smoke shard $SLURM_ARRAY_TASK_ID finished"
