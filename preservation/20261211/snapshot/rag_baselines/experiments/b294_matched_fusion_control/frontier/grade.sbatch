#!/bin/bash
#SBATCH -J matched-fusion-grading
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0
#SBATCH -t 00:08:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b294_matched_fusion_control/logs/source-audit-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b294_matched_fusion_control/logs/source-audit-%j.err
set -euo pipefail
unset MASTER_ADDR MASTER_PORT
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines RUNTIME=/tmp/b181_grades_$SLURM_JOB_ID
EXP=$PROJECT/experiments/b294_matched_fusion_control
PY=$ROOT/multilingual_uncertainty/.venv/bin/python
mkdir -p "$RUNTIME"/{hf,xdg,tmp,apptainer}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash "$PROJECT/experiments/b138_state_aware_cascade/frontier/serve_judge.sh" > "$EXP/logs/teacher-server-$SLURM_JOB_ID.log" 2>&1 & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true;wait "$SPID" 2>/dev/null || true' EXIT
ready=0
for attempt in $(seq 1 600);do
 if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1;then ready=1;break;fi
 kill -0 "$SPID" || exit 1;sleep 1
done
test "$ready" -eq 1
"$PY" -m systems.b294_matched_fusion_control.grade judge --shard-index "$SLURM_ARRAY_TASK_ID" --num-shards 1

"$PY" -m systems.b294_matched_fusion_control.grade report

# Reuse this offline teacher after grading, without waiting for new student data.
# A failed source preflight prevents any new source-label-based fitting.
"$PY" -m systems.b296_actual_expert_training.source_audit pipeline --shard-index 0 --num-shards 1
