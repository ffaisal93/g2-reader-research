#!/bin/bash
#SBATCH -J b84_noadapter
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH --array=0-9%10
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b84_no_adapter_b83/logs/full_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b84_no_adapter_b83/logs/full_%A_%a.err

set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
SYSTEM=$PROJECT/systems/b84_no_adapter_b83
EXPERIMENT=$PROJECT/experiments/b84_no_adapter_b83
PACKET=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020
DATA=$PROJECT/experiments/b82_modular_agent/data/complete1514.jsonl
SIF=$SCRATCH/containers/vllm-rocm7.14.1-v0.23.0.sif
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python
TASK=$SLURM_ARRAY_TASK_ID
if [ "$TASK" -lt 5 ]; then
  ARM=qwen3_vl_2b
  MODE=visualbase
  MODEL_SOURCE=$SCRATCH/models/Qwen-Qwen3-VL-2B-Instruct
  MODEL_DIR=qwen3vl2b_base
  MODEL_NAME=qwen3vl2b_base
  LOCAL_TASK=$TASK
else
  ARM=qwen35_2b
  MODE=visual35base
  MODEL_SOURCE=$SCRATCH/models/Qwen-Qwen3.5-2B
  MODEL_DIR=qwen35_2b_base
  MODEL_NAME=qwen35_2b_base
  LOCAL_TASK=$((TASK-5))
fi
OUTPUT=$EXPERIMENT/$ARM/evaluation/complete1514
RUNTIME=/tmp/b84_${ARM}_${SLURM_JOB_ID}_${TASK}
PORT_BASE=8500
mkdir -p "$RUNTIME"/{models,home,hf,xdg,tmp,build,apptainer} "$OUTPUT/records" "$EXPERIMENT/logs"
test "$(wc -l < "$DATA")" -eq 1514
cp -a "$MODEL_SOURCE" "$RUNTIME/models/$MODEL_DIR"
cp "$SIF" "$RUNTIME/vllm.sif"
APPTAINER_TMPDIR=$RUNTIME/build apptainer build --sandbox "$RUNTIME/vllm_sandbox" "$RUNTIME/vllm.sif"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp
export APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT MAX_MODEL_LEN=8192
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest \
  bash "$PACKET/frontier/serve_one_task.sh" "$MODE" "$RUNTIME/models" "$PORT_BASE" \
  "$EXPERIMENT/logs" "server_${SLURM_ARRAY_JOB_ID}_${TASK}" "$RUNTIME" "$RUNTIME/vllm_sandbox" &
SERVER_PID=$!
cleanup() { kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }
trap cleanup EXIT
for i in $(seq 0 7); do
  ready=0
  for attempt in $(seq 1 480); do
    if curl -fsS "http://127.0.0.1:$((PORT_BASE+i))/health" >/dev/null 2>&1; then ready=1; break; fi
    kill -0 "$SERVER_PID" 2>/dev/null || exit 1
    sleep 1
  done
  [ "$ready" -eq 1 ] || exit 1
done
pids=()
for i in $(seq 0 7); do
  SHARD=$((LOCAL_TASK*8+i))
  "$PY" "$SYSTEM/run_agent.py" --data "$DATA" \
    --endpoint "http://127.0.0.1:$((PORT_BASE+i))/v1/chat/completions" --model "$MODEL_NAME" \
    --output "$OUTPUT" --shard-index "$SHARD" --num-shards 40 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo "$ARM complete1514 no-adapter task $TASK PASS"
