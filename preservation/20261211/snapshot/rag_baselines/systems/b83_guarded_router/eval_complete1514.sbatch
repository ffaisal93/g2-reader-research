#!/bin/bash
#SBATCH -J b83_full
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH --array=0-9%10
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b83_guarded_router/logs/full_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b83_guarded_router/logs/full_%A_%a.err

set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
SYSTEM=$PROJECT/systems/b83_guarded_router
B82_SYSTEM=$PROJECT/systems/b82_modular_agent
EXPERIMENT=$PROJECT/experiments/b83_guarded_router
B82_EXPERIMENT=$PROJECT/experiments/b82_modular_agent
SOURCE_MODEL=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/models_deploy/b47
ADAPTERS=$B82_EXPERIMENT/adapters
DATA=$B82_EXPERIMENT/data/complete1514.jsonl
OUTPUT=$EXPERIMENT/evaluation/complete1514_live
SIF=$SCRATCH/containers/vllm-rocm7.14.1-v0.23.0.sif
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python
RUNTIME=/tmp/b83_full_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
PORT_BASE=8800
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,build,apptainer} "$OUTPUT/records" "$EXPERIMENT/logs"
for task in search locate ask ground solve; do test -s "$ADAPTERS/$task/adapter_model.safetensors"; done
test "$(wc -l < "$DATA")" -eq 1514
cp -a "$SOURCE_MODEL" "$RUNTIME/model"
cp "$SIF" "$RUNTIME/vllm.sif"
APPTAINER_TMPDIR=$RUNTIME/build apptainer build --sandbox "$RUNTIME/vllm_sandbox" "$RUNTIME/vllm.sif"
LOCAL_MODEL=$RUNTIME/model SANDBOX=$RUNTIME/vllm_sandbox
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp
export APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
export RUNTIME LOCAL_MODEL SANDBOX PORT_BASE ADAPTERS
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest "$B82_SYSTEM/serve_modular_task.sh" \
  > "$EXPERIMENT/logs/full_servers_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1 &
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
  global_shard=$((SLURM_ARRAY_TASK_ID * 8 + i))
  "$PY" "$SYSTEM/run_guarded_agent.py" --data "$DATA" \
    --endpoint "http://127.0.0.1:$((PORT_BASE+i))/v1/chat/completions" \
    --output "$OUTPUT" --shard-index "$global_shard" --num-shards 80 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo "B83 complete1514 live generation shard ${SLURM_ARRAY_TASK_ID} PASS"
