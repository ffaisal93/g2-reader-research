#!/bin/bash
#SBATCH -J b118-preserve-vt
#SBATCH -p extended
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b118_preserve_visual_strength/logs/generate-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b118_preserve_visual_strength/logs/generate-%j.err
set -euo pipefail
unset MASTER_ADDR MASTER_PORT
ROOT=/lustre/orion/lrn088/scratch/faisalf; export PROJECT=$ROOT/rag_baselines
export EXP=$PROJECT/experiments/b118_preserve_visual_strength
export RUNTIME=/tmp/b118_${SLURM_JOB_ID}
PY=$ROOT/multilingual_uncertainty/.venv/bin/python
mkdir -p "$RUNTIME"/{base,b47,home,hf,xdg,tmp,build,apptainer} "$EXP/logs"
cp -a "$ROOT/models/Qwen-Qwen3.5-2B" "$RUNTIME/base/qwen35_2b_base"
cp -a "$PROJECT/training_packets/qwen35_b40_b47_optimized_20261022/outputs/delta16_base/b47/raw_merged" "$RUNTIME/b47/qwen35_2b_base"
cp "$ROOT/containers/vllm-rocm7.14.1-v0.23.0.sif" "$RUNTIME/vllm.sif"
APPTAINER_TMPDIR=$RUNTIME/build apptainer build --sandbox "$RUNTIME/vllm_sandbox" "$RUNTIME/vllm.sif"
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT MAX_MODEL_LEN=16384
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$EXP/frontier/serve.sh" & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true' EXIT
for i in $(seq 0 7); do
  ready=0
  for attempt in $(seq 1 600); do
    if curl -fsS "http://127.0.0.1:$((8500+i))/health" >/dev/null 2>&1; then ready=1; break; fi
    kill -0 "$SPID" || exit 1; sleep 1
  done
  test "$ready" -eq 1
done
pids=()
for i in $(seq 0 7); do
  if ((i<3)); then arm=b47_direct_notes; shard=$i; n=3
  elif ((i<6)); then arm=b47_preserve_raw; shard=$((i-3)); n=3
  else arm=base_source_patch; shard=$((i-6)); n=2; fi
  "$PY" "$PROJECT/systems/b118_preserve_visual_strength/run.py" generate --arm "$arm" \
    --endpoint "http://127.0.0.1:$((8500+i))/v1/chat/completions" --shard-index "$shard" --num-shards "$n" \
    > "$EXP/logs/client-${SLURM_JOB_ID}-${i}.log" 2>&1 & pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
for arm in b47_direct_notes b47_preserve_raw base_source_patch; do test "$(find "$EXP/pilot/$arm/records" -name '*.json' | wc -l)" -eq 200; done
