#!/bin/bash
#SBATCH -J b84_judge
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH --array=0-7%8
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b84_no_adapter_b83/logs/judge_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b84_no_adapter_b83/logs/judge_%A_%a.err

set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
SYSTEM=$PROJECT/systems/b84_no_adapter_b83
EXPERIMENT=$PROJECT/experiments/b84_no_adapter_b83
PACKET=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020
TASK=$SLURM_ARRAY_TASK_ID
if [ "$TASK" -lt 4 ]; then
  ARM=qwen3_vl_2b
  SHARD=$TASK
else
  ARM=qwen35_2b
  SHARD=$((TASK-4))
fi
RUNTIME=/tmp/b84_judge_${ARM}_${SLURM_JOB_ID}_${TASK}
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp} "$EXPERIMENT/logs" "$EXPERIMENT/$ARM/evaluation/semantic/records"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest \
  /bin/bash "$PROJECT/b78_vllm_serve_tp8.sh" > "$EXPERIMENT/logs/judge_server_${SLURM_ARRAY_JOB_ID}_${TASK}.log" 2>&1 &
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
"$SCRATCH/multilingual_uncertainty/.venv/bin/python" "$SYSTEM/judge.py" \
  --diagnostic "$PACKET/data/complete1514/diagnostic.jsonl" \
  --predictions "$EXPERIMENT/$ARM/evaluation/complete1514/records" \
  --output "$EXPERIMENT/$ARM/evaluation/semantic/records" --arm "$ARM" \
  --endpoint http://127.0.0.1:8000/v1/chat/completions --model Qwen3.5-27B --workers 8 \
  --shard-index "$SHARD" --num-shards 4
echo "$ARM semantic shard $SHARD PASS"
