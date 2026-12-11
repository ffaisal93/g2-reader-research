#!/bin/bash
#SBATCH -J state-cascade-judge
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-2%3
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b138_state_aware_cascade/logs/judge-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b138_state_aware_cascade/logs/judge-%A_%a.err
set -euo pipefail
unset MASTER_ADDR MASTER_PORT
ROOT=/lustre/orion/lrn088/scratch/faisalf;export PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b138_state_aware_cascade;PY=$ROOT/multilingual_uncertainty/.venv/bin/python
FAMILIES=(q3 q35 gemma4_e4b);FAMILY=${FAMILIES[$SLURM_ARRAY_TASK_ID]}
RUNTIME=/tmp/b138_judge_$SLURM_JOB_ID;mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,apptainer}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1
for ARM in direct text_repair full fusion;do test "$(find "$EXP/evaluation/$FAMILY/$ARM/records" -name '*.json' | wc -l)" -eq "${EXPECTED_RECORDS:-224}";done
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash "$PROJECT/b78_vllm_serve_tp8.sh" > "$EXP/logs/judge-server-$SLURM_JOB_ID.log" 2>&1 & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true;wait "$SPID" 2>/dev/null || true' EXIT
ready=0
for attempt in $(seq 1 600);do
 if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1;then ready=1;break;fi
 kill -0 "$SPID" || exit 1;sleep 1
done
test "$ready" -eq 1
for ARM in direct text_repair full fusion;do
 "$PY" "$PROJECT/experiments/b83_qwen35_2b_live_router/scripts/judge.py" --diagnostic "${DIAGNOSTIC_FILE:-$EXP/data/diagnostic_development.jsonl}" --predictions "$EXP/evaluation/$FAMILY/$ARM/records" --output "$EXP/evaluation/$FAMILY/$ARM/judgments" --endpoint http://127.0.0.1:8000/v1/chat/completions --arm "b138_${FAMILY}_$ARM" --workers 24 --shard-index 0 --num-shards 1
done
