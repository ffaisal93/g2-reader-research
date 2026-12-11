#!/bin/bash
#SBATCH -J b120-judge-parallel
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-3%4
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b120_compact_text/logs/parallel-judge-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b120_compact_text/logs/parallel-judge-%A_%a.err
set -euo pipefail
unset MASTER_ADDR MASTER_PORT
ROOT=/lustre/orion/lrn088/scratch/faisalf; PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b120_compact_text; PY=$ROOT/multilingual_uncertainty/.venv/bin/python
TASK=$SLURM_ARRAY_TASK_ID; ARM=base_fusion; if ((TASK>=2)); then ARM=b47_fusion; fi
SHARD=$((TASK%2)); PRED=$EXP/pilot/$ARM/records
DATA=$PROJECT/experiments/b117_preserving_text/pilot/diagnostic.jsonl
RUNTIME=/tmp/b120_parallel_judge_${SLURM_JOB_ID}_${TASK}
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,apptainer} "$EXP/logs"
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer PYTHONPATH=$PROJECT
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash "$PROJECT/b78_vllm_serve_tp8.sh" > "$EXP/logs/parallel-judge-server-${SLURM_ARRAY_JOB_ID}-${TASK}.log" 2>&1 & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true' EXIT
ready=0
for attempt in $(seq 1 600); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then ready=1; break; fi
  kill -0 "$SPID" || exit 1; sleep 1
done
test "$ready" -eq 1
for attempt in $(seq 1 600); do
  if "$PY" - "$DATA" "$PRED" "$SHARD" <<'PY'
import hashlib,json,sys
from pathlib import Path
data,pred,shard=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])
rows=[json.loads(line) for line in data.open() if line.strip()]
ids=[r['question_id'] for i,r in enumerate(rows) if i%2==shard]
raise SystemExit(0 if all((pred/(hashlib.sha256(q.encode()).hexdigest()+'.json')).exists() for q in ids) else 1)
PY
  then ready=2; break; fi
  kill -0 "$SPID" || exit 1; sleep 1
done
test "$ready" -eq 2
"$PY" "$PROJECT/experiments/b83_qwen35_2b_live_router/scripts/judge.py" \
  --diagnostic "$DATA" --predictions "$PRED" --output "$EXP/pilot/$ARM/judgments" \
  --endpoint http://127.0.0.1:8000/v1/chat/completions --arm "b120_$ARM" --workers 16 --shard-index "$SHARD" --num-shards 2
