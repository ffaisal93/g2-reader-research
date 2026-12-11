#!/bin/bash
#SBATCH -J b81_ans_base
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b81_agentic_2b_pilot/logs/answer_base_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b81_agentic_2b_pilot/logs/answer_base_%j.err

set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
SYSTEM=$PROJECT/systems/b81_agentic_2b_pilot
EXPERIMENT=$PROJECT/experiments/b81_agentic_2b_pilot
SOURCE_MODEL=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/models_deploy/b47
ARM=b47_base
OUTPUT=$EXPERIMENT/evaluation/answer_retention/$ARM
SIF=$SCRATCH/containers/vllm-rocm7.14.1-v0.23.0.sif
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python
RUNTIME=/tmp/b81_answer_${ARM}_${SLURM_JOB_ID}
PORT_BASE=8700
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,build,apptainer} "$OUTPUT/records" "$EXPERIMENT/logs"
cp -a "$SOURCE_MODEL" "$RUNTIME/model"
cp "$SIF" "$RUNTIME/vllm.sif"
APPTAINER_TMPDIR=$RUNTIME/build apptainer build --sandbox "$RUNTIME/vllm_sandbox" "$RUNTIME/vllm.sif"
LOCAL_MODEL=$RUNTIME/model SANDBOX=$RUNTIME/vllm_sandbox
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp
export APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
export RUNTIME LOCAL_MODEL SANDBOX PORT_BASE ARM
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest "$SYSTEM/serve_grounder_task.sh" \
  > "$EXPERIMENT/logs/answer_${ARM}_servers_${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
cleanup() { kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }
trap cleanup EXIT
for i in $(seq 0 7); do
  ready=0
  for attempt in $(seq 1 360); do
    if curl -fsS "http://127.0.0.1:$((PORT_BASE+i))/health" >/dev/null 2>&1; then ready=1; break; fi
    kill -0 "$SERVER_PID" 2>/dev/null || exit 1
    sleep 1
  done
  [ "$ready" -eq 1 ] || exit 1
done
pids=()
for i in $(seq 0 7); do
  "$PY" "$SYSTEM/run_answer_eval.py" --data "$EXPERIMENT/data/pilot/evaluation.jsonl" \
    --endpoint "http://127.0.0.1:$((PORT_BASE+i))/v1/chat/completions" --model "$ARM" --arm "$ARM" \
    --output "$OUTPUT" --shard-index "$i" --num-shards 8 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$PY" "$SYSTEM/summarize_answer.py" --output "$OUTPUT" --expected 100
echo "B81 answer retention $ARM PASS"
