#!/bin/bash
#SBATCH -J b106-judge
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-11%12
#SBATCH -t 00:10:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b106_visdom_generic_prompt_2271/logs/judge_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b106_visdom_generic_prompt_2271/logs/judge_%A_%a.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b106_visdom_generic_prompt_2271
PY=$ROOT/multilingual_uncertainty/.venv/bin/python
if (( SLURM_ARRAY_TASK_ID < 6 )); then ARM=q3; SHARD=$SLURM_ARRAY_TASK_ID; else ARM=q35; SHARD=$((SLURM_ARRAY_TASK_ID-6)); fi
PRED=$EXP/evaluation/$ARM/records
OUT=$EXP/evaluation/judgments/$ARM
RUNTIME=/tmp/b106_judge_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp} "$OUT" "$EXP/logs"
test "$(find "$PRED" -name '*.json' | wc -l)" -eq 2271
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest /bin/bash "$PROJECT/b78_vllm_serve_tp8.sh" > "$EXP/logs/judge_server_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1 & SPID=$!
cleanup(){ kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; }
trap cleanup EXIT
for attempt in $(seq 1 600); do curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1 && break; kill -0 "$SPID" || exit 1; sleep 1; done
"$PY" "$PROJECT/experiments/b83_qwen35_2b_live_router/scripts/judge.py" \
  --diagnostic "$EXP/data/full2271_diagnostic.jsonl" --predictions "$PRED" --output "$OUT" \
  --endpoint http://127.0.0.1:8000/v1/chat/completions --arm "visdom_generic_$ARM" --workers 16 \
  --shard-index "$SHARD" --num-shards 6
echo "$ARM judge shard $SHARD PASS"
