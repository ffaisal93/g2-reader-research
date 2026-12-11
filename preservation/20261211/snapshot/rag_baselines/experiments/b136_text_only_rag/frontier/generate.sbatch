#!/bin/bash
#SBATCH -J text-rag-baseline
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-13%20
#SBATCH -t 00:25:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b136_text_only_rag/logs/generate-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b136_text_only_rag/logs/generate-%A_%a.err
set -euo pipefail
unset MASTER_ADDR MASTER_PORT
ROOT=/lustre/orion/lrn088/scratch/faisalf;export PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b136_text_only_rag;PY=$ROOT/multilingual_uncertainty/.venv/bin/python
TASK=$SLURM_ARRAY_TASK_ID
export FAMILY=$("$PY" -c 'import json,sys; print(list(json.load(open(sys.argv[1])))[int(sys.argv[2])])' "$EXP/MODELS.json" "$TASK")
SOURCE=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["path"])' "$EXP/MODELS.json" "$FAMILY")
export MODEL_DTYPE=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["dtype"])' "$EXP/MODELS.json" "$FAMILY")
NODE=0
export RUNTIME=/tmp/b131_${SLURM_JOB_ID}_${TASK}
mkdir -p "$RUNTIME"/{home,hf,xdg,triton,tmp,build,apptainer} "$EXP/logs"
export APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/build
cp -a "$SOURCE" "$RUNTIME/model"
cp "$ROOT/containers/vllm-rocm7.14.1-v0.23.0.sif" "$RUNTIME/vllm.sif"
apptainer build --sandbox "$RUNTIME/sandbox" "$RUNTIME/vllm.sif"
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TRITON_CACHE_DIR=$RUNTIME/triton TMPDIR=$RUNTIME/tmp
export APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$EXP/frontier/serve.sh" > "$EXP/logs/server-${SLURM_ARRAY_JOB_ID}-${TASK}.log" 2>&1 & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true;wait "$SPID" 2>/dev/null || true' EXIT
for i in $(seq 0 7);do
 ready=0
 for attempt in $(seq 1 600);do
  if curl -fsS "http://127.0.0.1:$((8500+i))/health" >/dev/null 2>&1;then ready=1;break;fi
  kill -0 "$SPID" || exit 1;sleep 1
 done
 test "$ready" -eq 1
done
pids=()
for i in $(seq 0 7);do
 "$PY" "$PROJECT/systems/b136_text_only_rag/run.py" generate --family "$FAMILY" --endpoint "http://127.0.0.1:$((8500+i))/v1/chat/completions" \
  --shard-index "$((NODE*8+i))" --num-shards 8 > "$EXP/logs/client-${SLURM_ARRAY_JOB_ID}-${TASK}-${i}.log" 2>&1 & pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
echo "$FAMILY node $NODE complete"
