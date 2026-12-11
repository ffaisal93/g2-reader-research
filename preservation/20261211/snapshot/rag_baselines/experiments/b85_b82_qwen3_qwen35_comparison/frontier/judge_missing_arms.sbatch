#!/bin/bash
#SBATCH -J b85-b82-judge
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH --array=0-9%10
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b85_b82_qwen3_qwen35_comparison/logs/judge-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b85_b82_qwen3_qwen35_comparison/logs/judge-%A_%a.err
set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf; PROJECT=$SCRATCH/rag_baselines
EXP=$PROJECT/experiments/b85_b82_qwen3_qwen35_comparison
QEXP=$PROJECT/experiments/b83_qwen35_2b_live_router
PACKET=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python; RUNTIME=/tmp/b85_b82_judge_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp} "$EXP/logs"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest /bin/bash "$PROJECT/b78_vllm_serve_tp8.sh" \
  > "$EXP/logs/judge_server_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1 & SERVER_PID=$!
cleanup(){ kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }; trap cleanup EXIT
for attempt in $(seq 1 600); do curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1 && break; kill -0 "$SERVER_PID" || exit 1; sleep 1; done
for arm in prompt_qwen3_b82 prompt_qwen35_b82 trained_qwen35_b82; do
  if [ "$arm" = trained_qwen35_b82 ]; then predictions=$QEXP/evaluation/complete1514/lr5e5/b82/records; else predictions=$EXP/evaluation/$arm/records; fi
  output=$EXP/evaluation/$arm/judgments; mkdir -p "$output"
  "$PY" "$QEXP/scripts/judge.py" --diagnostic "$PACKET/data/complete1514/diagnostic.jsonl" \
    --predictions "$predictions" --output "$output" --endpoint http://127.0.0.1:8000/v1/chat/completions \
    --arm "$arm" --workers 8 --shard-index "$SLURM_ARRAY_TASK_ID" --num-shards 10
done
echo "B85 judge shard $SLURM_ARRAY_TASK_ID PASS"
