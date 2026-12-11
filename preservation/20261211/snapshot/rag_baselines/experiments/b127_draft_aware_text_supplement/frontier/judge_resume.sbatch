#!/bin/bash
#SBATCH -J b127-resume-judge
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=14%1
#SBATCH -t 00:10:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b126_b116_text_supplement/logs/judge-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b126_b116_text_supplement/logs/judge-%A_%a.err
set -euo pipefail
unset MASTER_ADDR MASTER_PORT
ROOT=/lustre/orion/lrn088/scratch/faisalf;PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b127_draft_aware_text_supplement;CONTROL=$PROJECT/experiments/b126_b116_text_supplement;PY=$ROOT/multilingual_uncertainty/.venv/bin/python
TASK=$SLURM_ARRAY_TASK_ID
if ((TASK<10));then FAMILY=q3;SHARD=$TASK;else FAMILY=q35;SHARD=$((TASK-10));fi
RUNTIME=/tmp/b126_127_judge_${SLURM_JOB_ID}_${TASK};mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,apptainer}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer PYTHONPATH=$PROJECT
for ARM in visual_only_512 cached_text384 regenerated_text512;do test "$(find "$CONTROL/evaluation/$FAMILY/$ARM/records" -name '*.json' | wc -l)" -eq 2271;done
test "$(find "$EXP/evaluation/$FAMILY/records" -name '*.json' | wc -l)" -eq 2271
if [ "$(find "$EXP/evaluation/$FAMILY/judgments" -name '*.json' | wc -l)" -eq 2271 ];then echo "All judgments already complete";exit 0;fi
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash "$PROJECT/b78_vllm_serve_tp8.sh" > "$EXP/logs/judge-server-${SLURM_ARRAY_JOB_ID}-${TASK}.log" 2>&1 & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true;wait "$SPID" 2>/dev/null || true' EXIT
ready=0
for attempt in $(seq 1 600);do
 if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1;then ready=1;break;fi
 kill -0 "$SPID" || exit 1;sleep 1
done
test "$ready" -eq 1
for ARM in visual_only_512 cached_text384 regenerated_text512 draft_aware_text512;do
 if [ "$ARM" = draft_aware_text512 ];then PRED=$EXP/evaluation/$FAMILY/records;OUT=$EXP/evaluation/$FAMILY/judgments;LABEL=b127_${FAMILY}_$ARM
 else PRED=$CONTROL/evaluation/$FAMILY/$ARM/records;OUT=$CONTROL/evaluation/$FAMILY/$ARM/judgments;LABEL=b126_${FAMILY}_$ARM;fi
 "$PY" "$PROJECT/experiments/b83_qwen35_2b_live_router/scripts/judge.py" \
  --diagnostic "$PROJECT/experiments/b104_visdom_reader_2271/data/full2271_diagnostic.jsonl" --predictions "$PRED" \
  --output "$OUT" --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --arm "$LABEL" --workers 24 --shard-index "$SHARD" --num-shards 10
done
