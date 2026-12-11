#!/bin/bash
#SBATCH -J b90-eval-qa
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 02:00:00
#SBATCH --array=0-7%8
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b90_balanced_taxonomy_qa/logs/eval_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b90_balanced_taxonomy_qa/logs/eval_%A_%a.err

set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
EXP=$PROJECT/experiments/b90_balanced_taxonomy_qa
SYSTEM=$PROJECT/systems/b90_balanced_taxonomy_qa
TASK=$SLURM_ARRAY_TASK_ID
RUNTIME=/tmp/b90_eval_${SLURM_ARRAY_JOB_ID}_${TASK}
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp} "$EXP/logs" "$EXP/generated/records"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT

srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest \
  bash "$PROJECT/b78_vllm_serve_tp8.sh" > "$EXP/logs/eval_server_${SLURM_ARRAY_JOB_ID}_${TASK}.log" 2>&1 &
PID=$!
cleanup(){ kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true; }
trap cleanup EXIT
ready=0
for i in $(seq 1 600); do
  if ! kill -0 "$PID" 2>/dev/null; then exit 1; fi
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then ready=1; break; fi
  sleep 1
done
[ "$ready" -eq 1 ] || exit 1

"$SCRATCH/multilingual_uncertainty/.venv/bin/python" "$SYSTEM/generate_validate.py" \
  --targets "$EXP/manifests/targets_eval_regen_1200.jsonl" \
  --sources "$EXP/manifests/sources_eval.jsonl" \
  --output "$EXP/generated/records" --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --shard-index "$TASK" --num-shards 1 --workers 8 --max-attempts 8 --seed-offset 600000
