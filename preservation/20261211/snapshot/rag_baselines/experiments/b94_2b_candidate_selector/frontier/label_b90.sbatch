#!/bin/bash
#SBATCH -J b94-b90-label
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-1%2
#SBATCH -t 00:20:00
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b94_2b_candidate_selector/logs/labels_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b94_2b_candidate_selector/logs/labels_%A_%a.err
set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf;PROJECT=$SCRATCH/rag_baselines;EXP=$PROJECT/experiments/b94_2b_candidate_selector
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python;TASK=$SLURM_ARRAY_TASK_ID;FAMILIES=(qwen3 qwen35);FAMILY=${FAMILIES[$TASK]}
RUNTIME=/tmp/b94_label_${FAMILY}_${SLURM_JOB_ID};mkdir -p "$RUNTIME"/{home,hf,xdg,tmp} "$EXP/logs" "$EXP/b90_labels/$FAMILY"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash "$PROJECT/b78_vllm_serve_tp8.sh" > "$EXP/logs/label_server_${SLURM_ARRAY_JOB_ID}_${TASK}.log" 2>&1 & PID=$!
cleanup(){ kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true; }
trap cleanup EXIT
for try in $(seq 1 600);do curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1&&break;kill -0 "$PID"||exit 1;sleep 1;done
"$PY" "$PROJECT/systems/b94_2b_candidate_selector/label_b90.py" --family "$FAMILY" --records "$EXP/b90_candidates/$FAMILY/records" --output "$EXP/b90_labels/$FAMILY" --endpoint http://127.0.0.1:8000/v1/chat/completions --workers 8
echo "$FAMILY labels PASS"
