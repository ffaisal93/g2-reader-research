#!/bin/bash
#SBATCH -J b78_txt_full
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --chdir=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
#SBATCH -t 01:00:00
#SBATCH --array=0-3
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/b78_text_evidence_teacher_v1/logs/full_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/b78_text_evidence_teacher_v1/logs/full_%A_%a.err

set -euo pipefail
TASK_ROOT=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$TASK_ROOT/rag_baselines
OUT=$PROJECT/b78_text_evidence_teacher_v1
MODEL=$TASK_ROOT/models/Qwen-Qwen3.5-27B
SIF=$TASK_ROOT/containers/vllm-rocm7.14.1-v0.23.0.sif
PORT=8000
RUNTIME=$TASK_ROOT/runtime/b78_text_teacher/$SLURM_JOB_ID

export HOME=$RUNTIME/home
export HF_HOME=$RUNTIME/hf
export XDG_CACHE_HOME=$RUNTIME/xdg
export TMPDIR=$RUNTIME/tmp
export TMP=$TMPDIR TEMP=$TMPDIR
mkdir -p "$HOME" "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$OUT/logs" "$OUT/full/records"
test -s "$SIF"
test -s "$MODEL/model.safetensors.index.json"

echo "job=$SLURM_JOB_ID task=$SLURM_ARRAY_TASK_ID host=$(hostname -f) gpus=${SLURM_JOB_GPUS:-unknown}"
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest \
  /bin/bash "$PROJECT/b78_vllm_serve_tp8.sh" \
  > "$OUT/logs/vllm_server_full_${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true' EXIT

ready=0
for attempt in $(seq 1 900); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "vLLM exited before ready"
    tail -150 "$OUT/logs/vllm_server_full_${SLURM_JOB_ID}.log" || true
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ready=1; break; fi
  sleep 1
done
if [ "$ready" -ne 1 ]; then echo "vLLM readiness timeout"; exit 1; fi

export TEXT_MODE=full TEXT_TASK_ID=$SLURM_ARRAY_TASK_ID TEXT_SHARDS=4 TEXT_CONCURRENCY=8 VLLM_PORT=$PORT
$TASK_ROOT/multilingual_uncertainty/.venv/bin/python \
  "$PROJECT/systems/b78_text_grounding/text_evidence_worker.py"

echo "full shard $SLURM_ARRAY_TASK_ID finished"
