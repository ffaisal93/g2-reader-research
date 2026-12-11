#!/bin/bash
#SBATCH -J b85-prompt-b82
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH --array=0-9%10
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b85_b82_qwen3_qwen35_comparison/logs/prompt-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b85_b82_qwen3_qwen35_comparison/logs/prompt-%A_%a.err
set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf; PROJECT=$SCRATCH/rag_baselines
EXP=$PROJECT/experiments/b85_b82_qwen3_qwen35_comparison
RUNNER=$PROJECT/experiments/b83_qwen35_2b_live_router/scripts/run_b82_full.py
PACKET=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020
DATA=$PROJECT/experiments/b82_modular_agent/data/complete1514.jsonl
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python; SIF=$SCRATCH/containers/vllm-rocm7.14.1-v0.23.0.sif
TASK=$SLURM_ARRAY_TASK_ID
if [ "$TASK" -lt 5 ]; then
  ARM=prompt_qwen3_b82; MODE=visualbase; MODEL_SOURCE=$SCRATCH/models/Qwen-Qwen3-VL-2B-Instruct
  MODEL_DIR=qwen3vl2b_base; MODEL_NAME=qwen3vl2b_base; LOCAL_TASK=$TASK
else
  ARM=prompt_qwen35_b82; MODE=visual35base; MODEL_SOURCE=$SCRATCH/models/Qwen-Qwen3.5-2B
  MODEL_DIR=qwen35_2b_base; MODEL_NAME=qwen35_2b_base; LOCAL_TASK=$((TASK-5))
fi
OUTPUT=$EXP/evaluation/$ARM; RUNTIME=/tmp/b85_${ARM}_${SLURM_JOB_ID}_${TASK}; PORT_BASE=8500
mkdir -p "$RUNTIME"/{models,home,hf,xdg,tmp,build,apptainer,endpoints} "$OUTPUT/records" "$EXP/logs"
cp -a "$MODEL_SOURCE" "$RUNTIME/models/$MODEL_DIR"; cp "$SIF" "$RUNTIME/vllm.sif"
APPTAINER_TMPDIR=$RUNTIME/build apptainer build --sandbox "$RUNTIME/vllm_sandbox" "$RUNTIME/vllm.sif"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp
export APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT MAX_MODEL_LEN=8192
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest \
  bash "$PACKET/frontier/serve_one_task.sh" "$MODE" "$RUNTIME/models" "$PORT_BASE" \
  "$EXP/logs" "prompt_server_${SLURM_ARRAY_JOB_ID}_${TASK}" "$RUNTIME" "$RUNTIME/vllm_sandbox" & SERVER_PID=$!
cleanup(){ kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }; trap cleanup EXIT
for i in $(seq 0 7); do for attempt in $(seq 1 480); do curl -fsS "http://127.0.0.1:$((PORT_BASE+i))/health" >/dev/null 2>&1 && break; kill -0 "$SERVER_PID" || exit 1; sleep 1; done; done
pids=()
for i in $(seq 0 7); do
  port=$((PORT_BASE+i)); endpoint=http://127.0.0.1:$port/v1/chat/completions
  cat > "$RUNTIME/endpoints/$i.json" <<EOF
{"direct":"$endpoint","search":"$endpoint","locate":"$endpoint","ground":"$endpoint","solve":"$endpoint"}
EOF
  shard=$((LOCAL_TASK*8+i))
  "$PY" "$RUNNER" --data "$DATA" --endpoint-map "$RUNTIME/endpoints/$i.json" --output "$OUTPUT" \
    --model-name "$MODEL_NAME" --shard-index "$shard" --num-shards 40 \
    > "$EXP/logs/prompt_client_${SLURM_ARRAY_JOB_ID}_${TASK}_${i}.log" 2>&1 & pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo "$ARM shard $TASK PASS"
