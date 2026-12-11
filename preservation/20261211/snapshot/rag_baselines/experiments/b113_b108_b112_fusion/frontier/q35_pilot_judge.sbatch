#!/bin/bash
#SBATCH -J b113q35-judge
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b113_b108_b112_fusion/logs/q35_pilot_judge_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b113_b108_b112_fusion/logs/q35_pilot_judge_%j.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b113_b108_b112_fusion
PY=$ROOT/multilingual_uncertainty/.venv/bin/python
RUNTIME=/tmp/b113q35_judge_${SLURM_JOB_ID}
OUT=$EXP/diagnostic/q35/judgments
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp} "$OUT" "$EXP/logs"
test "$(find "$EXP/diagnostic/q35/records" -name '*.json' | wc -l)" -eq 150
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest /bin/bash "$PROJECT/b78_vllm_serve_tp8.sh" > "$EXP/logs/q35_pilot_judge_server_${SLURM_JOB_ID}.log" 2>&1 & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true' EXIT
for attempt in $(seq 1 600); do curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1 && break; kill -0 "$SPID" || exit 1; sleep 1; done
"$PY" "$PROJECT/experiments/b83_qwen35_2b_live_router/scripts/judge.py" \
  --diagnostic "$EXP/diagnostic/q35/diagnostic.jsonl" \
  --predictions "$EXP/diagnostic/q35/records" --output "$OUT" \
  --endpoint http://127.0.0.1:8000/v1/chat/completions --arm b113_q35_pilot \
  --workers 16 --shard-index 0 --num-shards 1
echo "B113 Q35 pilot judge PASS"
