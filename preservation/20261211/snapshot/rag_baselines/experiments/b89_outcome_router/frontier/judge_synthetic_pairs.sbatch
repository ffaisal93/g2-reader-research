#!/bin/bash
#SBATCH -J b89-judge-synth
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:25:00
#SBATCH --array=0-9%10
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b89_outcome_router/logs/judge_synth_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b89_outcome_router/logs/judge_synth_%A_%a.err
set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf; PROJECT=$SCRATCH/rag_baselines; EXP=$PROJECT/experiments/b89_outcome_router
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python; TASK=$SLURM_ARRAY_TASK_ID
RUNTIME=/tmp/b89_judge_${SLURM_JOB_ID}_${TASK}
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp} "$EXP/logs" "$EXP/judgments_synthetic/qwen3/records" "$EXP/judgments_synthetic/qwen35/records"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest /bin/bash "$PROJECT/b78_vllm_serve_tp8.sh" \
 > "$EXP/logs/judge_synth_server_${SLURM_ARRAY_JOB_ID}_${TASK}.log" 2>&1 & SERVER_PID=$!
cleanup(){ kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }; trap cleanup EXIT
for attempt in $(seq 1 600); do curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1 && break; kill -0 "$SERVER_PID" || exit 1; sleep 1; done
for family in qwen3 qwen35; do
 "$PY" "$PROJECT/systems/b89_outcome_router/judge_pairs.py" --data "$EXP/data/synthetic_validated.jsonl" \
  --predictions "$EXP/outcomes_synthetic/$family/records" --output "$EXP/judgments_synthetic/$family/records" --family "$family" \
  --endpoint http://127.0.0.1:8000/v1/chat/completions --shard-index "$TASK" --num-shards 10 --workers 8
done
echo "synthetic pair judging PASS"
