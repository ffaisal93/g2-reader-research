#!/bin/bash
#SBATCH -J q35-b82-jfull
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-9%10
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b83_qwen35_2b_live_router/logs/judge-b82-full-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b83_qwen35_2b_live_router/logs/judge-b82-full-%A_%a.err
set -euo pipefail
: "${BANK:?submit selected BANK}"
SCRATCH=/lustre/orion/lrn088/scratch/faisalf; PROJECT=$SCRATCH/rag_baselines
EXP=$PROJECT/experiments/b83_qwen35_2b_live_router; PACKET=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python; RUNTIME=/tmp/q35_b82_jfull_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp} "$EXP/evaluation/complete1514/$BANK/b82_judgments" "$EXP/logs"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest /bin/bash "$PROJECT/b78_vllm_serve_tp8.sh" \
  > "$EXP/logs/judge_b82_full_server_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1 & SERVER_PID=$!
cleanup(){ kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }; trap cleanup EXIT
for attempt in $(seq 1 600); do curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1 && break; kill -0 "$SERVER_PID" || exit 1; sleep 1; done
"$PY" "$EXP/scripts/judge.py" --diagnostic "$PACKET/data/complete1514/diagnostic.jsonl" \
  --predictions "$EXP/evaluation/complete1514/$BANK/b82/records" --output "$EXP/evaluation/complete1514/$BANK/b82_judgments" \
  --endpoint http://127.0.0.1:8000/v1/chat/completions --arm q35_b82 --workers 8 \
  --shard-index "$SLURM_ARRAY_TASK_ID" --num-shards 10
echo "$BANK B82 judge shard $SLURM_ARRAY_TASK_ID PASS"
