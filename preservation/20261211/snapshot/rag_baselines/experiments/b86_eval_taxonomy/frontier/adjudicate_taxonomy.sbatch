#!/bin/bash
#SBATCH -J b86-tax-adjudicate
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:10:00
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b86_eval_taxonomy/logs/adjudicate_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b86_eval_taxonomy/logs/adjudicate_%j.err

set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
SYSTEM=$PROJECT/systems/b86_eval_taxonomy
EXPERIMENT=$PROJECT/experiments/b86_eval_taxonomy
PACKET=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020
RUNTIME=/tmp/b86_taxonomy_adjudicate_${SLURM_JOB_ID}
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp} "$EXPERIMENT/logs"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT

srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest \
  /bin/bash "$PROJECT/b78_vllm_serve_tp8.sh" \
  > "$EXPERIMENT/logs/adjudicate_server_${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
cleanup() { kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }
trap cleanup EXIT
ready=0
for attempt in $(seq 1 480); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then exit 1; fi
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then ready=1; break; fi
  sleep 1
done
[ "$ready" -eq 1 ] || exit 1

for TAXONOMY in planning cardinality; do
  OUTPUT=$EXPERIMENT/adjudication/$TAXONOMY/records
  mkdir -p "$OUTPUT"
  "$SCRATCH/multilingual_uncertainty/.venv/bin/python" "$SYSTEM/judge_taxonomy.py" \
    --diagnostic "$PACKET/data/complete1514/diagnostic.jsonl" \
    --question-ids "$EXPERIMENT/adjudication/question_ids.txt" \
    --output "$OUTPUT" --taxonomy "$TAXONOMY" --replicate 0 \
    --endpoint http://127.0.0.1:8000/v1/chat/completions \
    --model Qwen3.5-27B --workers 7 --temperature 0
  test "$(find "$OUTPUT" -maxdepth 1 -type f -name '*.json' | wc -l)" -eq 7
done
