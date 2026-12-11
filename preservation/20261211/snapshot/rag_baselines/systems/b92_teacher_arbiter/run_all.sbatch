#!/bin/bash
#SBATCH -J b92-arbiter
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH --array=0-9%10
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b92_teacher_arbiter/logs/arbiter_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b92_teacher_arbiter/logs/arbiter_%A_%a.err
set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
EXP=$PROJECT/experiments/b92_teacher_arbiter
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python
TASK=$SLURM_ARRAY_TASK_ID
RUNTIME=/tmp/b92_${SLURM_JOB_ID}_${TASK}
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp} "$EXP/logs"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest /bin/bash "$PROJECT/b78_vllm_serve_tp8.sh" \
  > "$EXP/logs/server_${SLURM_ARRAY_JOB_ID}_${TASK}.log" 2>&1 & SERVER_PID=$!
cleanup(){ kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }
trap cleanup EXIT
for attempt in $(seq 1 600); do
  curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1 && break
  kill -0 "$SERVER_PID" || exit 1
  sleep 1
done

run_one(){
  local family=$1 split=$2 tax=$3 output=$4; shift 4
  "$PY" "$PROJECT/systems/b92_teacher_arbiter/run_arbiter.py" "$@" \
    --taxonomy-models "$tax" --family "$family" --split "$split" --output "$output" \
    --endpoint http://127.0.0.1:8000/v1/chat/completions --shard-index "$TASK" --num-shards 10 --workers 8
}

# Calibration records are processed first so thresholds can be frozen from training-side data only.
run_one qwen3 train "$PROJECT/experiments/b88_taxonomy_router/results/qwen3/models" "$EXP/train/qwen3" \
  --records "$PROJECT/experiments/b89_outcome_router/outcomes/qwen3/records" \
  --records "$PROJECT/experiments/b89_outcome_router/outcomes_synthetic/qwen3/records"
run_one qwen35 train "$PROJECT/experiments/b88_taxonomy_router/results/qwen35/models" "$EXP/train/qwen35" \
  --records "$PROJECT/experiments/b89_outcome_router/outcomes/qwen35/records" \
  --records "$PROJECT/experiments/b89_outcome_router/outcomes_synthetic/qwen35/records"
run_one qwen3 eval "$PROJECT/experiments/b88_taxonomy_router/results/qwen3/models" "$EXP/eval/qwen3" \
  --records "$PROJECT/experiments/b82_modular_agent/evaluation/complete1514_selected/records"
run_one qwen35 eval "$PROJECT/experiments/b88_taxonomy_router/results/qwen35/models" "$EXP/eval/qwen35" \
  --records "$PROJECT/experiments/b83_qwen35_2b_live_router/evaluation/complete1514/lr5e5/b82/records"
echo "B92 arbiter shard $TASK PASS"
