#!/bin/bash
#SBATCH -J b123-512-judge
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --array=0-5%6
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:20:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b123_supported_preservation/logs/judge-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b123_supported_preservation/logs/judge-%A_%a.err
set -euo pipefail
unset MASTER_ADDR MASTER_PORT
ROOT=/lustre/orion/lrn088/scratch/faisalf;PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b123_supported_preservation;PY=$ROOT/multilingual_uncertainty/.venv/bin/python
RUNTIME=/tmp/b123_judge_${SLURM_JOB_ID};mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,apptainer} "$EXP/logs"
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer PYTHONPATH=$PROJECT
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash "$PROJECT/b78_vllm_serve_tp8.sh" > "$EXP/logs/judge-server-${SLURM_JOB_ID}.log" 2>&1 & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true;wait "$SPID" 2>/dev/null || true' EXIT
ready=0
for attempt in $(seq 1 600);do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1;then ready=1;break;fi
  kill -0 "$SPID" || exit 1;sleep 1
done
test "$ready" -eq 1
FAMILIES=(q3 q35);ARMS=(original_visual visual_control text_supplement)
FAMILY=${FAMILIES[$((SLURM_ARRAY_TASK_ID/3))]};ARM=${ARMS[$((SLURM_ARRAY_TASK_ID%3))]}
"$PY" "$PROJECT/experiments/b83_qwen35_2b_live_router/scripts/judge.py" \
 --diagnostic "$EXP/data/diagnostic.jsonl" --predictions "$EXP/pilot_solver512/$FAMILY/$ARM/records" \
 --output "$EXP/pilot_solver512/$FAMILY/$ARM/judgments" --endpoint http://127.0.0.1:8000/v1/chat/completions \
 --arm "b123_512_${FAMILY}_$ARM" --workers 16 --shard-index 0 --num-shards 1
