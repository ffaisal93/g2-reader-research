#!/bin/bash
#SBATCH -J b90-smoke
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b90_balanced_taxonomy_qa/logs/smoke_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b90_balanced_taxonomy_qa/logs/smoke_%j.err

set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
EXP=$PROJECT/experiments/b90_balanced_taxonomy_qa
SYSTEM=$PROJECT/systems/b90_balanced_taxonomy_qa
RUNTIME=/tmp/b90_smoke_${SLURM_JOB_ID}
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp} "$EXP/logs" "$EXP/smoke/records"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT

srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest \
  bash "$PROJECT/b78_vllm_serve_tp8.sh" > "$EXP/logs/smoke_server_${SLURM_JOB_ID}.log" 2>&1 &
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

for SPLIT in train eval; do
  "$SCRATCH/multilingual_uncertainty/.venv/bin/python" "$SYSTEM/generate_validate.py" \
    --targets "$EXP/manifests/targets_${SPLIT}.jsonl" \
    --sources "$EXP/manifests/sources_${SPLIT}.jsonl" \
    --output "$EXP/smoke/records" --endpoint http://127.0.0.1:8000/v1/chat/completions \
    --shard-index 0 --num-shards 1 --workers 4 --max-attempts 3 --limit 4
done
test "$(find "$EXP/smoke/records" -type f -name '*.json' | wc -l)" -eq 8
echo "B90 smoke PASS"
