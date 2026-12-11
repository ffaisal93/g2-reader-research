#!/bin/bash
#SBATCH -J b116-q35-judge
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b116_simple_preserving_solver/logs/pilot-judge-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b116_simple_preserving_solver/logs/pilot-judge-%j.err
set -euo pipefail
unset MASTER_ADDR MASTER_PORT
ROOT=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b116_simple_preserving_solver
PY=$ROOT/multilingual_uncertainty/.venv/bin/python
PREDICTION_SET=${PREDICTION_SET:-predictions}; JUDGMENT_SET=${JUDGMENT_SET:-judgments}; ARM=${ARM:-b116_q35_pilot}
RUNTIME=/tmp/b116_q35_judge_${SLURM_JOB_ID}
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp} "$EXP/diagnostic/q35/$JUDGMENT_SET" "$EXP/logs"
test "$(find "$EXP/diagnostic/q35/$PREDICTION_SET" -name '*.json' | wc -l)" -eq 150
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest /bin/bash "$PROJECT/b78_vllm_serve_tp8.sh" \
  > "$EXP/logs/pilot-judge-server-${SLURM_JOB_ID}.log" 2>&1 & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true' EXIT
for attempt in $(seq 1 600); do
  curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1 && break
  kill -0 "$SPID" || exit 1
  sleep 1
done
"$PY" "$PROJECT/experiments/b83_qwen35_2b_live_router/scripts/judge.py" \
  --diagnostic "$EXP/diagnostic/q35/diagnostic.jsonl" \
  --predictions "$EXP/diagnostic/q35/$PREDICTION_SET" --output "$EXP/diagnostic/q35/$JUDGMENT_SET" \
  --endpoint http://127.0.0.1:8000/v1/chat/completions --arm "$ARM" --workers 16 \
  --shard-index 0 --num-shards 1
test "$(find "$EXP/diagnostic/q35/$JUDGMENT_SET" -name '*.json' | wc -l)" -eq 150
echo "B116 pilot judgment PASS"
