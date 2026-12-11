#!/bin/bash
#SBATCH -J b116-q35-jfull
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-11%12
#SBATCH -t 00:12:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b116_simple_preserving_solver/logs/full-judge-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b116_simple_preserving_solver/logs/full-judge-%A_%a.err
set -euo pipefail
unset MASTER_ADDR MASTER_PORT
ROOT=/lustre/orion/lrn088/scratch/faisalf; PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b116_simple_preserving_solver
PY=$ROOT/multilingual_uncertainty/.venv/bin/python; SHARD=$SLURM_ARRAY_TASK_ID; NUM_SHARDS=${NUM_SHARDS:-12}
RUNTIME=/tmp/b116_q35_jfull_${SLURM_JOB_ID}_${SHARD}
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp} "$EXP/full/q35/judgments" "$EXP/logs"
test "$(find "$EXP/full/q35/records" -name '*.json' | wc -l)" -eq 2271
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest /bin/bash "$PROJECT/b78_vllm_serve_tp8.sh" \
  > "$EXP/logs/full-judge-server-${SLURM_ARRAY_JOB_ID}-${SHARD}.log" 2>&1 & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true' EXIT
for attempt in $(seq 1 600); do curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1 && break; kill -0 "$SPID" || exit 1; sleep 1; done
"$PY" "$PROJECT/experiments/b83_qwen35_2b_live_router/scripts/judge.py" \
  --diagnostic "$PROJECT/experiments/b104_visdom_reader_2271/data/full2271_diagnostic.jsonl" \
  --predictions "$EXP/full/q35/records" --output "$EXP/full/q35/judgments" \
  --endpoint http://127.0.0.1:8000/v1/chat/completions --arm b116_q35_full --workers 16 \
  --shard-index "$SHARD" --num-shards "$NUM_SHARDS"
