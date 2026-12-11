#!/bin/bash
#SBATCH -J b122-ground-jparallel
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-2%3
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b122_text_guided_ground/logs/jparallel-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b122_text_guided_ground/logs/jparallel-%A_%a.err
set -euo pipefail
unset MASTER_ADDR MASTER_PORT
ROOT=/lustre/orion/lrn088/scratch/faisalf;PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b122_text_guided_ground;PY=$ROOT/multilingual_uncertainty/.venv/bin/python
RUNTIME=/tmp/b122_jparallel_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,apptainer} "$EXP/logs"
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer PYTHONPATH=$PROJECT
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash "$PROJECT/b78_vllm_serve_tp8.sh" > "$EXP/logs/jparallel-server-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}.log" 2>&1 & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true;wait "$SPID" 2>/dev/null || true' EXIT
ready=0
for attempt in $(seq 1 600);do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1;then ready=1;break;fi
  kill -0 "$SPID" || exit 1;sleep 1
done
test "$ready" -eq 1
for ARM in visual_control text_guided;do
  complete=0
  for attempt in $(seq 1 600);do
    if [ "$(find "$EXP/pilot/$ARM/records" -name '*.json' 2>/dev/null | wc -l)" -eq 200 ];then complete=1;break;fi
    kill -0 "$SPID" || exit 1;sleep 1
  done
  test "$complete" -eq 1
  "$PY" "$PROJECT/experiments/b83_qwen35_2b_live_router/scripts/judge.py" \
    --diagnostic "$PROJECT/experiments/b117_preserving_text/pilot/diagnostic.jsonl" --predictions "$EXP/pilot/$ARM/records" \
    --output "$EXP/pilot/$ARM/judgments" --endpoint http://127.0.0.1:8000/v1/chat/completions \
    --arm "b122_$ARM" --workers 16 --shard-index "$SLURM_ARRAY_TASK_ID" --num-shards 3
done
