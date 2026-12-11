#!/bin/bash
#SBATCH -J b75_vcorrect
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --chdir=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
#SBATCH -t 00:30:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/b75_qwen3vl32b_evidence_teacher_v1/logs/visual_correction_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/b75_qwen3vl32b_evidence_teacher_v1/logs/visual_correction_%j.err

set -euo pipefail
PROJECT=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
OUT=$PROJECT/b75_qwen3vl32b_evidence_teacher_v1
PORT=8000
TASK_ID=${CORRECTION_TASK_ID:?Submit with CORRECTION_TASK_ID set to 0, 1, 2, or 3}

mkdir -p "$OUT/logs" "$OUT/visual_correction/records"
echo "job_id=$SLURM_JOB_ID correction_task=$TASK_ID host=$(hostname -f) gpu_ids=${SLURM_JOB_GPUS:-unknown}"

srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest \
  /bin/bash "$PROJECT/b75_vllm_serve_tp8.sh" \
  > "$OUT/logs/vllm_server_visual_correction_${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true' EXIT

ready=0
for attempt in $(seq 1 900); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "vLLM exited before ready"
    tail -150 "$OUT/logs/vllm_server_visual_correction_${SLURM_JOB_ID}.log" || true
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 1
done
test "$ready" -eq 1

export CORRECTION_TASK_ID=$TASK_ID CORRECTION_SHARDS=4 CORRECTION_CONCURRENCY=8 VLLM_PORT=$PORT
/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python \
  "$PROJECT/b75_visual_correction_worker.py"

echo "visual correction shard $TASK_ID finished"
