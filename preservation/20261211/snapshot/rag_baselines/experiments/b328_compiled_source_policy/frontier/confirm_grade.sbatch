#!/bin/bash
#SBATCH -J frozen-confirm-judge
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b328_compiled_source_policy/logs/grade-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b328_compiled_source_policy/logs/grade-%A_%a.err
set -euo pipefail
unset MASTER_ADDR MASTER_PORT
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines RUNTIME=/tmp/b328_grades_$SLURM_JOB_ID
EXP=$PROJECT/experiments/b328_compiled_source_policy
PY=$ROOT/multilingual_uncertainty/.venv/bin/python
mkdir -p "$RUNTIME"/{hf,xdg,tmp,apptainer}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash "$PROJECT/experiments/b328_compiled_source_policy/frontier/teacher_server.sh" > "$EXP/logs/teacher-server-$SLURM_JOB_ID.log" 2>&1 & SPID=$!
cleanup(){
 task_rc=$?;trap - EXIT;kill "$SPID" 2>/dev/null || true;wait "$SPID" 2>/dev/null || true
 case "$RUNTIME" in /tmp/b328_grades_*) rm -rf -- "$RUNTIME" "/tmp/b328_teacher_${SLURM_JOB_ID}_0";; esac
 "$PY" -B -m systems.b328_compiled_source_policy.workflow --once || true
 exit "$task_rc"
};trap cleanup EXIT
ready=0
for attempt in $(seq 1 600);do
 if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1;then ready=1;break;fi
 kill -0 "$SPID" || exit 1;sleep 1
done
test "$ready" -eq 1
"$PY" -m systems.b328_compiled_source_policy.primary live --shard-index "$SLURM_ARRAY_TASK_ID" --num-shards 1
