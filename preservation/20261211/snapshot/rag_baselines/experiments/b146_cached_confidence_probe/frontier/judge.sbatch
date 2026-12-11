#!/bin/bash
#SBATCH -J cached-confidence-labels
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-3
#SBATCH -t 00:08:00
#SBATCH --time-min=00:07:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b146_cached_confidence_probe/logs/cached-confidence-labels-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b146_cached_confidence_probe/logs/cached-confidence-labels-%A_%a.err
set -euo pipefail
unset MASTER_ADDR MASTER_PORT
ROOT=/lustre/orion/lrn088/scratch/faisalf;export PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b146_cached_confidence_probe;PY=$ROOT/multilingual_uncertainty/.venv/bin/python

RUNTIME=/tmp/b138_judge_$SLURM_JOB_ID;mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,apptainer}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1
flock "$EXP/LABEL_PREP.lock" "$PY" -m systems.b146_cached_confidence_probe.labels
MISSING_COUNT=$("$PY" -m systems.b146_cached_confidence_probe.labels --count-shard-missing --shard-index "$SLURM_ARRAY_TASK_ID" --num-shards 4)
if [[ "$MISSING_COUNT" -eq 0 ]]; then exit 0; fi
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash "$PROJECT/experiments/b138_state_aware_cascade/frontier/serve_judge.sh" > "$PROJECT/experiments/b146_cached_confidence_probe/logs/transfer-judge-server-$SLURM_JOB_ID.log" 2>&1 & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true;wait "$SPID" 2>/dev/null || true' EXIT
ready=0
for attempt in $(seq 1 600);do
 if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1;then ready=1;break;fi
 kill -0 "$SPID" || exit 1;sleep 1
done
test "$ready" -eq 1
"$PY" "$PROJECT/experiments/b83_qwen35_2b_live_router/scripts/judge.py" --diagnostic "$EXP/primary/diagnostic.jsonl" --predictions "$EXP/primary/records" --output "$EXP/primary/judgments" --endpoint http://127.0.0.1:8000/v1/chat/completions --arm anonymous --workers 48 --shard-index "$SLURM_ARRAY_TASK_ID" --num-shards "4"


