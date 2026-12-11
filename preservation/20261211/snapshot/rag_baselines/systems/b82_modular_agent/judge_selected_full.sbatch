#!/bin/bash
#SBATCH -J b82_fulljudge
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH --array=0-3%4
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b82_modular_agent/logs/full_judge_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b82_modular_agent/logs/full_judge_%A_%a.err

set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
SYSTEM=$PROJECT/systems/b82_modular_agent
EXPERIMENT=$PROJECT/experiments/b82_modular_agent
PACKET=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020
RUNTIME=/tmp/b82_full_judge_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp} "$EXPERIMENT/logs" "$EXPERIMENT/evaluation/complete1514_semantic/records"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest \
  /bin/bash "$PROJECT/b78_vllm_serve_tp8.sh" > "$EXPERIMENT/logs/full_judge_server_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1 &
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
"$SCRATCH/multilingual_uncertainty/.venv/bin/python" "$SYSTEM/judge_selected_full.py" \
  --diagnostic "$PACKET/data/complete1514/diagnostic.jsonl" \
  --predictions "$EXPERIMENT/evaluation/complete1514_selected/records" \
  --output "$EXPERIMENT/evaluation/complete1514_semantic/records" \
  --endpoint http://127.0.0.1:8000/v1/chat/completions --model Qwen3.5-27B --workers 8 \
  --shard-index "$SLURM_ARRAY_TASK_ID" --num-shards 4
echo "B82 complete1514 semantic shard ${SLURM_ARRAY_TASK_ID} PASS"
