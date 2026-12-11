#!/bin/bash
#SBATCH -J native-policy-labels
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-3
#SBATCH -t 00:12:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b156_native_source_clean_policy/logs/teacher-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b156_native_source_clean_policy/logs/teacher-%j.err
set -euo pipefail
unset MASTER_ADDR MASTER_PORT
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b156_native_source_clean_policy
PY=$ROOT/multilingual_uncertainty/.venv/bin/python
RUNTIME=/tmp/b138_judge_$SLURM_JOB_ID
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,apptainer}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash "$PROJECT/experiments/b138_state_aware_cascade/frontier/serve_judge.sh" > "$EXP/logs/extra-server-$SLURM_JOB_ID.log" 2>&1 & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true;wait "$SPID" 2>/dev/null || true' EXIT
ready=0
for attempt in $(seq 1 600);do
 if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1;then ready=1;break;fi
 kill -0 "$SPID" || exit 1;sleep 1
done
test "$ready" -eq 1
ARGS=(--shard-index "$SLURM_ARRAY_TASK_ID" --num-shards "${NUM_SHARDS:-4}" --input-tag "${INPUT_TAG:-}")
if test "${SPAN_PREFLIGHT:-0}" = 1;then ARGS+=(--span-preflight);fi
"$PY" -m systems.b156_native_source_clean_policy.teacher judge "${ARGS[@]}"
