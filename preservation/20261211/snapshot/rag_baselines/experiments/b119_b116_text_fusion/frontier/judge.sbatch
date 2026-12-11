#!/bin/bash
#SBATCH -J b119-fusion-judge
#SBATCH -p extended
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b119_b116_text_fusion/logs/judge-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b119_b116_text_fusion/logs/judge-%j.err
set -euo pipefail
unset MASTER_ADDR MASTER_PORT
ROOT=/lustre/orion/lrn088/scratch/faisalf; PROJECT=$ROOT/rag_baselines
EXP=${EXPERIMENT_DIR:-$PROJECT/experiments/b119_b116_text_fusion}; PY=$ROOT/multilingual_uncertainty/.venv/bin/python
REPORT_RUNNER=${GENERATION_RUNNER:-$PROJECT/systems/b119_b116_text_fusion/run.py}
PREFIX=${JUDGE_PREFIX:-b119}
RUNTIME=/tmp/b119_judge_${SLURM_JOB_ID}
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,apptainer} "$EXP/logs"
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer PYTHONPATH=$PROJECT
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash "$PROJECT/b78_vllm_serve_tp8.sh" > "$EXP/logs/judge-server-${SLURM_JOB_ID}.log" 2>&1 & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true' EXIT
ready=0
for attempt in $(seq 1 600); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then ready=1; break; fi
  kill -0 "$SPID" || exit 1; sleep 1
done
test "$ready" -eq 1
for arm in base_fusion b47_fusion; do
  "$PY" "$PROJECT/experiments/b83_qwen35_2b_live_router/scripts/judge.py" \
    --diagnostic "$PROJECT/experiments/b117_preserving_text/pilot/diagnostic.jsonl" \
    --predictions "$EXP/pilot/$arm/records" --output "$EXP/pilot/$arm/judgments" \
    --endpoint http://127.0.0.1:8000/v1/chat/completions --arm "${PREFIX}_$arm" --workers 16 --shard-index 0 --num-shards 1
done
"$PY" "$REPORT_RUNNER" report
