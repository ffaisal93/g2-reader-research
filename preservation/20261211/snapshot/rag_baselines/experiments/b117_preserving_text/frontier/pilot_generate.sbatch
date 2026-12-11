#!/bin/bash
#SBATCH -J b117-text-pilot
#SBATCH -p extended
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:12:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b117_preserving_text/logs/generate-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b117_preserving_text/logs/generate-%j.err
set -euo pipefail
unset MASTER_ADDR MASTER_PORT
ROOT=/lustre/orion/lrn088/scratch/faisalf; PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b117_preserving_text
PACKET=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020
PY=$ROOT/multilingual_uncertainty/.venv/bin/python
RUNTIME=/tmp/b117_${SLURM_JOB_ID}
mkdir -p "$RUNTIME"/{models,home,hf,xdg,tmp,build,apptainer} "$EXP/logs"
cp -a "$ROOT/models/Qwen-Qwen3.5-2B" "$RUNTIME/models/qwen35_2b_base"
cp "$ROOT/containers/vllm-rocm7.14.1-v0.23.0.sif" "$RUNTIME/vllm.sif"
APPTAINER_TMPDIR=$RUNTIME/build apptainer build --sandbox "$RUNTIME/vllm_sandbox" "$RUNTIME/vllm.sif"
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp
export APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT MAX_MODEL_LEN=8192
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$PACKET/frontier/serve_one_task.sh" visual35base "$RUNTIME/models" 8500 "$EXP/logs" "server_${SLURM_JOB_ID}" "$RUNTIME" "$RUNTIME/vllm_sandbox" & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true' EXIT
for i in $(seq 0 7); do
  ready=0
  for attempt in $(seq 1 480); do
    if curl -fsS "http://127.0.0.1:$((8500+i))/health" >/dev/null 2>&1; then ready=1; break; fi
    kill -0 "$SPID" || exit 1; sleep 1
  done
  test "$ready" -eq 1
done
pids=()
for i in $(seq 0 7); do
  arm=direct_text; test "$i" -lt 4 || arm=b116_text
  nshards=4; shard=$((i%4))
  if [ "${VERIFIED_ONLY:-0}" = 1 ]; then arm=verified_text; nshards=8; shard=$i; fi
  "$PY" "$PROJECT/systems/b117_preserving_text/run.py" generate --arm "$arm" \
    --endpoint "http://127.0.0.1:$((8500+i))/v1/chat/completions" --shard-index "$shard" --num-shards "$nshards" \
    > "$EXP/logs/client-${SLURM_JOB_ID}-${i}.log" 2>&1 & pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
arms='direct_text b116_text'; if [ "${VERIFIED_ONLY:-0}" = 1 ]; then arms=verified_text; fi
for arm in $arms; do test "$(find "$EXP/pilot/$arm/records" -name '*.json' | wc -l)" -eq 200; done
echo 'B117 pilot generation complete'
