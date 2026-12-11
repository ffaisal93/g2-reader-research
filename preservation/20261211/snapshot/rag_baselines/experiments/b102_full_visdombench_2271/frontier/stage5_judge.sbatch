#!/bin/bash
#SBATCH -J b102-judge
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-9%10
#SBATCH -t 00:30:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b102_full_visdombench_2271/logs/judge_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b102_full_visdombench_2271/logs/judge_%A_%a.err

set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
EXP=$PROJECT/experiments/b102_full_visdombench_2271
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python
JUDGE=$PROJECT/experiments/b83_qwen35_2b_live_router/scripts/judge.py
ARMS=(q3_base q3_prompt_b82 q3_b47 q3_trained_b82 q3_b98 q35_base q35_prompt_b82 q35_b47 q35_trained_b82 q35_b98)
ARM=${ARMS[$SLURM_ARRAY_TASK_ID]}
if [[ $ARM == *_base || $ARM == *_b47 || $ARM == *_b98 ]]; then PRED=$EXP/evaluation/arms/$ARM/records; else PRED=$EXP/evaluation/$ARM/records; fi
OUT=$EXP/evaluation/judgments/$ARM
RUNTIME=/tmp/b102_judge_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp} "$OUT" "$EXP/logs"
test "$(find "$PRED" -name '*.json' | wc -l)" -eq 757
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest /bin/bash "$PROJECT/b78_vllm_serve_tp8.sh" > "$EXP/logs/judge_server_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1 & SPID=$!
cleanup(){ kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; }
trap cleanup EXIT
for attempt in $(seq 1 600); do curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1 && break; kill -0 "$SPID" || exit 1; sleep 1; done
"$PY" "$JUDGE" --diagnostic "$EXP/data/missing757_diagnostic.jsonl" --predictions "$PRED" --output "$OUT" --endpoint http://127.0.0.1:8000/v1/chat/completions --arm "$ARM" --workers 16 --shard-index 0 --num-shards 1
test "$(find "$OUT" -name '*.json' | wc -l)" -eq 757
echo "$ARM judge PASS"
