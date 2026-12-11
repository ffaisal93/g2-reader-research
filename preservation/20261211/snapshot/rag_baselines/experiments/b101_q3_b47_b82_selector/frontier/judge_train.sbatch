#!/bin/bash
#SBATCH -J b101-judge
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-9%10
#SBATCH -t 00:20:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b101_q3_b47_b82_selector/logs/judge_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b101_q3_b47_b82_selector/logs/judge_%A_%a.err
set -euo pipefail
S=/lustre/orion/lrn088/scratch/faisalf; P=$S/rag_baselines; E=$P/experiments/b101_q3_b47_b82_selector
PY=$S/multilingual_uncertainty/.venv/bin/python; J=$P/experiments/b83_qwen35_2b_live_router/scripts/judge.py
R=/tmp/b101_judge_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
mkdir -p "$R"/{home,hf,xdg,tmp} "$E/logs"
export HOME=$R/home HF_HOME=$R/hf XDG_CACHE_HOME=$R/xdg TMPDIR=$R/tmp PYTHONPATH=$P
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest \
  /bin/bash "$P/b78_vllm_serve_tp8.sh" > "$E/logs/judge_server_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1 & SPID=$!
cleanup(){ kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; }; trap cleanup EXIT
for z in $(seq 1 600); do curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1 && break; kill -0 "$SPID" || exit 1; sleep 1; done
for ARM in train_b47 train_b82; do
  "$PY" "$J" --diagnostic "$E/data/train_diagnostic.jsonl" \
    --predictions "$E/evaluation/arms/$ARM/records" --output "$E/evaluation/judgments/$ARM" \
    --endpoint http://127.0.0.1:8000/v1/chat/completions --arm "$ARM" --workers 12 \
    --shard-index "$SLURM_ARRAY_TASK_ID" --num-shards 10
done
