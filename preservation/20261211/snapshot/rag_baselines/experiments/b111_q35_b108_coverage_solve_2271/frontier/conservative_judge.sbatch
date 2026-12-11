#!/bin/bash
#SBATCH -J b111c-judge
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b111_q35_b108_coverage_solve_2271/logs/conservative_judge_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b111_q35_b108_coverage_solve_2271/logs/conservative_judge_%j.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b111_q35_b108_coverage_solve_2271
PY=$ROOT/multilingual_uncertainty/.venv/bin/python
RUNTIME=/tmp/b111c_judge_${SLURM_JOB_ID}
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp} "$EXP/diagnostic/conservative_judgments" "$EXP/logs"
test "$(find "$EXP/diagnostic/conservative_records" -name '*.json' | wc -l)" -eq 100
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest /bin/bash "$PROJECT/b78_vllm_serve_tp8.sh" > "$EXP/logs/conservative_judge_server_${SLURM_JOB_ID}.log" 2>&1 & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true' EXIT
for attempt in $(seq 1 600); do curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1 && break; kill -0 "$SPID" || exit 1; sleep 1; done
"$PY" "$PROJECT/experiments/b83_qwen35_2b_live_router/scripts/judge.py" \
  --diagnostic "$EXP/diagnostic/diagnostic100.jsonl" \
  --predictions "$EXP/diagnostic/conservative_records" --output "$EXP/diagnostic/conservative_judgments" \
  --endpoint http://127.0.0.1:8000/v1/chat/completions --arm b111_conservative \
  --workers 16 --shard-index 0 --num-shards 1
echo "B111 conservative diagnostic judge PASS"
