#!/bin/bash
#SBATCH -J b88-label
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:30:00
#SBATCH --array=0-14%10
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b88_taxonomy_router/logs/label_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b88_taxonomy_router/logs/label_%A_%a.err

set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
EXPERIMENT=$PROJECT/experiments/b88_taxonomy_router
TASK=$SLURM_ARRAY_TASK_ID
if [ "$TASK" -lt 5 ]; then TAXONOMY=planning; REPLICATE=$TASK
elif [ "$TASK" -lt 10 ]; then TAXONOMY=cardinality; REPLICATE=$((TASK-5))
else TAXONOMY=operation; REPLICATE=$((TASK-10)); fi
RUNTIME=/tmp/b88_label_${SLURM_JOB_ID}_${TASK}
OUTPUT=$EXPERIMENT/votes/$TAXONOMY/run_${REPLICATE}/records
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp} "$EXPERIMENT/logs" "$OUTPUT"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest \
  /bin/bash "$PROJECT/b78_vllm_serve_tp8.sh" > "$EXPERIMENT/logs/server_${SLURM_ARRAY_JOB_ID}_${TASK}.log" 2>&1 &
SERVER_PID=$!
cleanup() { kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }
trap cleanup EXIT
ready=0
for attempt in $(seq 1 600); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then exit 1; fi
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then ready=1; break; fi
  sleep 1
done
[ "$ready" -eq 1 ] || exit 1
"$SCRATCH/multilingual_uncertainty/.venv/bin/python" "$PROJECT/systems/b88_taxonomy_router/judge_training_taxonomy.py" \
  --questions "$EXPERIMENT/data/training_questions.jsonl" --output "$OUTPUT" \
  --taxonomy "$TAXONOMY" --replicate "$REPLICATE" \
  --endpoint http://127.0.0.1:8000/v1/chat/completions --model Qwen3.5-27B --workers 8
expected=$(wc -l < "$EXPERIMENT/data/training_questions.jsonl")
test "$(find "$OUTPUT" -maxdepth 1 -type f -name '*.json' | wc -l)" -eq "$expected"
echo "$TAXONOMY replicate $REPLICATE PASS"
