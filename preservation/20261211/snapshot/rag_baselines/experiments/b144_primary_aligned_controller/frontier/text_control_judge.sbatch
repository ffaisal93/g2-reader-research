#!/bin/bash
#SBATCH -J text-control-judge
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0
#SBATCH -t 00:08:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b144_primary_aligned_controller/logs/text-control-judge-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b144_primary_aligned_controller/logs/text-control-judge-%A_%a.err
set -euo pipefail
unset MASTER_ADDR MASTER_PORT
ROOT=/lustre/orion/lrn088/scratch/faisalf;export PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b144_primary_aligned_controller/confirmation;PY=$ROOT/multilingual_uncertainty/.venv/bin/python

RUNTIME=/tmp/b138_judge_$SLURM_JOB_ID;mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,apptainer}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1
"$PY" -m systems.b144_primary_aligned_controller.text_control_report --prepare
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash "$PROJECT/experiments/b138_state_aware_cascade/frontier/serve_judge.sh" > "$PROJECT/experiments/b144_primary_aligned_controller/logs/transfer-judge-server-$SLURM_JOB_ID.log" 2>&1 & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true;wait "$SPID" 2>/dev/null || true' EXIT
ready=0
for attempt in $(seq 1 600);do
 if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1;then ready=1;break;fi
 kill -0 "$SPID" || exit 1;sleep 1
done
test "$ready" -eq 1
"$PY" "$PROJECT/experiments/b83_qwen35_2b_live_router/scripts/judge.py" --diagnostic "$EXP/text_control_canonical/diagnostic.jsonl" --predictions "$EXP/text_control_canonical/records" --output "$EXP/text_control_canonical/judgments" --endpoint http://127.0.0.1:8000/v1/chat/completions --arm anonymous --workers 48 --shard-index "$SLURM_ARRAY_TASK_ID" --num-shards "1"

"$PY" -m systems.b144_primary_aligned_controller.text_control_report --report
