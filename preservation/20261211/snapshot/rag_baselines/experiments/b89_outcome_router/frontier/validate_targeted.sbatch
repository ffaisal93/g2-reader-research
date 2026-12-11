#!/bin/bash
#SBATCH -J b89-val-synth
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:30:00
#SBATCH --array=0-1%2
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b89_outcome_router/logs/validate_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b89_outcome_router/logs/validate_%A_%a.err
set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf; PROJECT=$SCRATCH/rag_baselines; EXP=$PROJECT/experiments/b89_outcome_router; TASK=$SLURM_ARRAY_TASK_ID
RUNTIME=/tmp/b89_validate_${SLURM_JOB_ID}_${TASK}; mkdir -p "$RUNTIME"/{home,hf,xdg,tmp} "$EXP/logs" "$EXP/synthetic/validated"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash "$PROJECT/b78_vllm_serve_tp8.sh" > "$EXP/logs/validate_server_${SLURM_ARRAY_JOB_ID}_${TASK}.log" 2>&1 & PID=$!
cleanup(){ kill "$PID" 2>/dev/null||true;wait "$PID" 2>/dev/null||true;};trap cleanup EXIT
for i in $(seq 1 600);do curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1&&break;kill -0 "$PID"||exit 1;sleep 1;done
"$SCRATCH/multilingual_uncertainty/.venv/bin/python" "$PROJECT/systems/b89_outcome_router/validate_targeted.py" --generated "$EXP/synthetic/generated" --output "$EXP/synthetic/validated" --endpoint http://127.0.0.1:8000/v1/chat/completions --shard-index "$TASK" --num-shards 2 --workers 8
