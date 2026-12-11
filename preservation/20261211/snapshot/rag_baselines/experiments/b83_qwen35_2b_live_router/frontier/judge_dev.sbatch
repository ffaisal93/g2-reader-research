#!/bin/bash
#SBATCH -J q35-b83-jdev
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:12:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b83_qwen35_2b_live_router/logs/judge-dev-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b83_qwen35_2b_live_router/logs/judge-dev-%j.err
set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf; PROJECT=$SCRATCH/rag_baselines
EXP=$PROJECT/experiments/b83_qwen35_2b_live_router; PACKET=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python; RUNTIME=/tmp/q35_b83_jdev_$SLURM_JOB_ID
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp} "$EXP/evaluation/dev150_judgments" "$EXP/logs"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest /bin/bash "$PROJECT/b78_vllm_serve_tp8.sh" \
  > "$EXP/logs/judge_dev_server_${SLURM_JOB_ID}.log" 2>&1 & SERVER_PID=$!
cleanup(){ kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }; trap cleanup EXIT
for attempt in $(seq 1 600); do curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1 && break; kill -0 "$SERVER_PID" || exit 1; sleep 1; done
for bank in lr1e5 lr5e5; do for kind in b82 b83; do arm=q35_${bank}_${kind}; "$PY" "$EXP/scripts/judge.py" \
  --diagnostic "$PACKET/data/dev150/diagnostic.jsonl" --predictions "$EXP/evaluation/dev150/$bank/$kind/records" \
  --output "$EXP/evaluation/dev150_judgments" --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --arm "$arm" --workers 8 --shard-index 0 --num-shards 1; done; done
test "$(find "$EXP/evaluation/dev150_judgments" -name '*.json' | wc -l)" -eq 600
echo dev_judge_PASS
