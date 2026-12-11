#!/bin/bash
#SBATCH -J b75_q35_vllm
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --chdir=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
#SBATCH -t 00:30:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/b75_qwen3vl32b_evidence_teacher_v1/logs/vllm_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/b75_qwen3vl32b_evidence_teacher_v1/logs/vllm_%j.err

set -euo pipefail
PROJECT=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
OUT=$PROJECT/b75_qwen3vl32b_evidence_teacher_v1
MODEL=/lustre/orion/lrn088/scratch/faisalf/models/Qwen-Qwen3.5-27B
SIF=$OUT/cache/vllm_rocm_0.21.0.sif
mkdir -p "$OUT/logs" "$OUT/cache/hf" "$OUT/cache/triton" "$OUT/cache/xdg" "$OUT/home" "$OUT/tmp/$SLURM_JOB_ID"

export APPTAINERENV_HF_HOME="$OUT/cache/hf"
export APPTAINERENV_HUGGINGFACE_HUB_CACHE="$OUT/cache/hf/hub"
export APPTAINERENV_TRITON_CACHE_DIR="$OUT/cache/triton"
export APPTAINERENV_TMPDIR="$OUT/tmp/$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$OUT/cache/xdg"

echo "job_id=$SLURM_JOB_ID"
echo "host=$(hostname -f)"
echo "addresses=$(hostname -I)"
echo "model=$MODEL"
echo "container=$SIF"
test -s "$SIF"

apptainer exec --home "$OUT/home:/work/home" \
  --bind "$MODEL:/model:ro,$OUT:/work" \
  --env HF_HOME=/work/cache/hf \
  --env HUGGINGFACE_HUB_CACHE=/work/cache/hf/hub \
  --env TRITON_CACHE_DIR=/work/cache/triton \
  --env XDG_CACHE_HOME=/work/cache/xdg \
  --env TMPDIR=/work/tmp/$SLURM_JOB_ID \
  "$SIF" vllm serve /model \
    --host 0.0.0.0 \
    --port 8000 \
    --served-model-name Qwen3.5-27B \
    --tensor-parallel-size 8 \
    --dtype bfloat16 \
    --max-model-len 16384 \
    --max-num-seqs 8 \
    --gpu-memory-utilization 0.90 \
    --limit-mm-per-prompt.image 5 \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    >"$OUT/logs/vllm_server_$SLURM_JOB_ID.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true' EXIT

ready=0
for attempt in $(seq 1 900); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "vLLM server exited before becoming ready"
    tail -200 "$OUT/logs/vllm_server_$SLURM_JOB_ID.log" || true
    exit 1
  fi
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 1
done
if [ "$ready" -ne 1 ]; then
  echo "vLLM did not become ready within 15 minutes"
  tail -200 "$OUT/logs/vllm_server_$SLURM_JOB_ID.log" || true
  exit 1
fi

echo "VLLM_ENDPOINT=http://$(hostname -f):8000/v1"
echo "VLLM_BASE_URL=http://$(hostname -f):8000/v1"
echo "Request helper: python3 $PROJECT/b75_vllm_request.py --index 0 --prompt-file <prompt.txt> --base-url http://$(hostname -f):8000/v1"

# Exercise the real vision endpoint with a five-page, arithmetic example. The
# endpoint then stays available for interactive prompt experiments.
python3 "$PROJECT/b75_vllm_request.py" --index 0 --base-url http://127.0.0.1:8000/v1 --max-tokens 500 \
  >"$OUT/logs/vllm_initial_request_$SLURM_JOB_ID.json" 2>&1

echo "Initial multimodal request finished; endpoint remains available until the 30-minute allocation ends."
wait "$SERVER_PID"
