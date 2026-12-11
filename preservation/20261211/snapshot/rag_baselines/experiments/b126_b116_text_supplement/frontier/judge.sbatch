#!/bin/bash
#SBATCH -J b126-gap-judge
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-19%20
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b126_b116_text_supplement/logs/judge-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b126_b116_text_supplement/logs/judge-%A_%a.err
set -euo pipefail
unset MASTER_ADDR MASTER_PORT
ROOT=/lustre/orion/lrn088/scratch/faisalf;PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b126_b116_text_supplement;PY=$ROOT/multilingual_uncertainty/.venv/bin/python
TASK=$SLURM_ARRAY_TASK_ID
if ((TASK<10));then FAMILY=q3;SHARD=$TASK;else FAMILY=q35;SHARD=$((TASK-10));fi
RUNTIME=/tmp/b126_judge_${SLURM_JOB_ID}_${TASK};mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,apptainer}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer PYTHONPATH=$PROJECT
for ARM in visual_only_512 cached_text384 regenerated_text512;do test "$(find "$EXP/evaluation/$FAMILY/$ARM/records" -name '*.json' | wc -l)" -eq 2271;done
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash "$PROJECT/b78_vllm_serve_tp8.sh" > "$EXP/logs/judge-server-${SLURM_ARRAY_JOB_ID}-${TASK}.log" 2>&1 & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true;wait "$SPID" 2>/dev/null || true' EXIT
ready=0
for attempt in $(seq 1 600);do
 if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1;then ready=1;break;fi
 kill -0 "$SPID" || exit 1;sleep 1
done
test "$ready" -eq 1
for ARM in visual_only_512 cached_text384 regenerated_text512;do
 "$PY" "$PROJECT/experiments/b83_qwen35_2b_live_router/scripts/judge.py" \
  --diagnostic "$PROJECT/experiments/b104_visdom_reader_2271/data/full2271_diagnostic.jsonl" --predictions "$EXP/evaluation/$FAMILY/$ARM/records" \
  --output "$EXP/evaluation/$FAMILY/$ARM/judgments" --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --arm "b126_${FAMILY}_$ARM" --workers 16 --shard-index "$SHARD" --num-shards 10
done
