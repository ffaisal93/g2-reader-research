#!/bin/bash
#SBATCH -J b116-q35-pilot
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b116_simple_preserving_solver/logs/pilot-generate-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b116_simple_preserving_solver/logs/pilot-generate-%j.err
set -euo pipefail
unset MASTER_ADDR MASTER_PORT
ROOT=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b116_simple_preserving_solver
PACKET=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020
RUNNER=$PROJECT/systems/b116_simple_preserving_solver/run.py
PY=$ROOT/multilingual_uncertainty/.venv/bin/python
SIF=$ROOT/containers/vllm-rocm7.14.1-v0.23.0.sif
RUNTIME=/tmp/b116_q35_pilot_${SLURM_JOB_ID}
STRATEGY=${STRATEGY:-editor}; OUTPUT_NAME=${OUTPUT_NAME:-predictions}
OUTPUT=$EXP/diagnostic/q35/$OUTPUT_NAME
mkdir -p "$RUNTIME"/{models,home,hf,xdg,tmp,build,apptainer,endpoints} "$OUTPUT" "$EXP/logs"
cp -a "$ROOT/models/Qwen-Qwen3.5-2B" "$RUNTIME/models/qwen35_2b_base"
cp "$SIF" "$RUNTIME/vllm.sif"
APPTAINER_TMPDIR=$RUNTIME/build apptainer build --sandbox "$RUNTIME/vllm_sandbox" "$RUNTIME/vllm.sif"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp
export APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT MAX_MODEL_LEN=8192 MAX_NUM_SEQS=16
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest \
  bash "$PACKET/frontier/serve_one_task.sh" visual35base "$RUNTIME/models" 8500 \
  "$EXP/logs" "pilot_server_${SLURM_JOB_ID}" "$RUNTIME" "$RUNTIME/vllm_sandbox" & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true' EXIT
for i in $(seq 0 7); do
  for attempt in $(seq 1 480); do
    curl -fsS "http://127.0.0.1:$((8500+i))/health" >/dev/null 2>&1 && break
    kill -0 "$SPID" || exit 1
    sleep 1
  done
done
pids=()
for i in $(seq 0 7); do
  "$PY" "$RUNNER" \
    --traces "$PROJECT/experiments/b85_b82_qwen3_qwen35_comparison/evaluation/prompt_qwen35_b82/records" "$PROJECT/experiments/b102_full_visdombench_2271/evaluation/q35_prompt_b82/records" \
    --manifest "$EXP/diagnostic/q35/MANIFEST.json" \
    --endpoint "http://127.0.0.1:$((8500+i))/v1/chat/completions" --model qwen35_2b_base \
    --output "$OUTPUT" --strategy "$STRATEGY" --shard-index "$i" --num-shards 8 \
    > "$EXP/logs/pilot-client-${SLURM_JOB_ID}-${i}.log" 2>&1 & pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
test "$(find "$OUTPUT" -name '*.json' | wc -l)" -eq 150
echo "B116 $STRATEGY pilot generation PASS"
