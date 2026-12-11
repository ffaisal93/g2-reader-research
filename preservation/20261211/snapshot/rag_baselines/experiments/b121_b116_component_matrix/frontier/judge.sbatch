#!/bin/bash
#SBATCH -J b121-matrix-judge
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b121_b116_component_matrix/logs/judge-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b121_b116_component_matrix/logs/judge-%A_%a.err
set -euo pipefail
unset MASTER_ADDR MASTER_PORT
ROOT=/lustre/orion/lrn088/scratch/faisalf;PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b121_b116_component_matrix;PY=$ROOT/multilingual_uncertainty/.venv/bin/python
SHARD=$SLURM_ARRAY_TASK_ID;RUNTIME=/tmp/b121_judge_${SLURM_JOB_ID}_${SHARD}
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,apptainer} "$EXP/logs"
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer PYTHONPATH=$PROJECT
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash "$PROJECT/b78_vllm_serve_tp8.sh" > "$EXP/logs/judge-server-${SLURM_ARRAY_JOB_ID}-${SHARD}.log" 2>&1 & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true;wait "$SPID" 2>/dev/null || true' EXIT
ready=0
for attempt in $(seq 1 600);do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1;then ready=1;break;fi
  kill -0 "$SPID" || exit 1;sleep 1
done
test "$ready" -eq 1
"$PY" "$PROJECT/systems/b121_b116_component_matrix/run.py" judge \
 --endpoint http://127.0.0.1:8000/v1/chat/completions --shard-index "$SHARD" --num-shards 24 --workers 16
