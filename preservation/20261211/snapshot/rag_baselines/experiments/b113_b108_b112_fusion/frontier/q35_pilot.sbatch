#!/bin/bash
#SBATCH -J b113q35-pilot
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:20:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b113_b108_b112_fusion/logs/q35_pilot_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b113_b108_b112_fusion/logs/q35_pilot_%j.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b113_b108_b112_fusion
PY=$ROOT/multilingual_uncertainty/.venv/bin/python
SIF=$ROOT/containers/vllm-rocm7.14.1-v0.23.0.sif
SOURCE=$PROJECT/training_packets/qwen35_b40_b47_optimized_20261022/outputs/delta16_base/b47/raw_merged
RUNTIME=/tmp/b113q35_${SLURM_JOB_ID}
PORT_BASE=$((27000 + (SLURM_JOB_ID % 300)*8))
mkdir -p "$RUNTIME"/{models,home,hf,xdg,tmp,build,apptainer} "$EXP"/{diagnostic/q35/records,logs}
cp "$SIF" "$RUNTIME/vllm.sif"
APPTAINER_TMPDIR=$RUNTIME/build apptainer build --sandbox "$RUNTIME/vllm_sandbox" "$RUNTIME/vllm.sif"
cp -a "$SOURCE" "$RUNTIME/models/qwen35_2b_base"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp
export APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
export RUNTIME PORT_BASE SANDBOX=$RUNTIME/vllm_sandbox LOG_ROOT=$EXP/logs LOG_PREFIX=q35_pilot_server_${SLURM_JOB_ID} MAX_MODEL_LEN=16384 MAX_NUM_SEQS=4
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/frontier/serve_one_task.sh" visual35base "$RUNTIME/models" "$PORT_BASE" "$EXP/logs" "$LOG_PREFIX" "$RUNTIME" "$SANDBOX" & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true' EXIT
for i in $(seq 0 7); do for attempt in $(seq 1 600); do curl -fsS "http://127.0.0.1:$((PORT_BASE+i))/health" >/dev/null 2>&1 && break; kill -0 "$SPID" || exit 1; sleep 1; done; done
pids=()
for i in $(seq 0 7); do
  "$PY" "$PROJECT/systems/b113_b108_b112_fusion/run.py" \
    --b112 "$PROJECT/experiments/b112_planned_b47_vt_2271/evaluation/q35/records" \
    --b108 "$PROJECT/experiments/b108_visual_priority_b82_vt_q35_2271/evaluation/records" \
    --manifest "$EXP/diagnostic/q35/MANIFEST.json" \
    --endpoint "http://127.0.0.1:$((PORT_BASE+i))/v1/chat/completions" --model qwen35_2b_base \
    --output "$EXP/diagnostic/q35/records" --shard-index "$i" --num-shards 8 \
    > "$EXP/logs/q35_pilot_client_${SLURM_JOB_ID}_${i}.log" 2>&1 & pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
test "$(find "$EXP/diagnostic/q35/records" -name '*.json' | wc -l)" -eq 150
echo "B113 Q35 pilot PASS"
