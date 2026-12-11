#!/bin/bash
#SBATCH -J b82_judge
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:20:00
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b82_modular_agent/logs/judge_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b82_modular_agent/logs/judge_%j.err

set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
SYSTEM=$PROJECT/systems/b82_modular_agent
EXPERIMENT=$PROJECT/experiments/b82_modular_agent
RUNTIME=$SCRATCH/runtime/b82_judge/$SLURM_JOB_ID
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp} "$EXPERIMENT/logs" "$EXPERIMENT/evaluation/judge_qwen35_27b/records"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT

srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest \
  /bin/bash "$PROJECT/b78_vllm_serve_tp8.sh" > "$EXPERIMENT/logs/judge_server_${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
cleanup() { kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }
trap cleanup EXIT
ready=0
for attempt in $(seq 1 600); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then tail -100 "$EXPERIMENT/logs/judge_server_${SLURM_JOB_ID}.log"; exit 1; fi
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then ready=1; break; fi
  sleep 1
done
[ "$ready" -eq 1 ] || exit 1

"$SCRATCH/multilingual_uncertainty/.venv/bin/python" "$SYSTEM/judge_modular.py" \
  --b82-records "$EXPERIMENT/evaluation/modular/records" \
  --b47-records "$PROJECT/experiments/b81_agentic_2b_pilot/evaluation/answer_retention/b47_base/records" \
  --evaluation-data "$PROJECT/experiments/b81_agentic_2b_pilot/data/pilot/evaluation.jsonl" \
  --output "$EXPERIMENT/evaluation/judge_qwen35_27b" \
  --endpoint http://127.0.0.1:8000/v1/chat/completions --model Qwen3.5-27B --workers 8

echo "B82 modular answer and evidence judge PASS"
