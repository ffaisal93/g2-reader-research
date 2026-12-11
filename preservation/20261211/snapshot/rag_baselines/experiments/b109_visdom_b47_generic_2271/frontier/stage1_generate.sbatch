#!/bin/bash
#SBATCH -J b109-gen
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-14%15
#SBATCH -t 00:20:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b109_visdom_b47_generic_2271/logs/gen_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b109_visdom_b47_generic_2271/logs/gen_%A_%a.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b109_visdom_b47_generic_2271
PY=$ROOT/multilingual_uncertainty/.venv/bin/python
SIF=$ROOT/containers/vllm-rocm7.14.1-v0.23.0.sif
TASK=$SLURM_ARRAY_TASK_ID
if (( TASK < 7 )); then
  FAMILY=q3; MODE=visualbase; MODEL=qwen3vl2b_base; SOURCE=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/models_deploy/b47; DIR=qwen3vl2b_base; NODE=$TASK; SHARDS=56
else
  FAMILY=q35; MODE=visual35base; MODEL=qwen35_2b_base; SOURCE=$PROJECT/training_packets/qwen35_b40_b47_optimized_20261022/outputs/delta16_base/b47/raw_merged; DIR=qwen35_2b_base; NODE=$((TASK-7)); SHARDS=64
fi
OUT=$EXP/evaluation/$FAMILY
RUNTIME=/tmp/b109_${FAMILY}_${SLURM_JOB_ID}_${TASK}
PORT_BASE=$((18000 + (SLURM_JOB_ID % 1000)*8))
mkdir -p "$RUNTIME"/{models,home,hf,xdg,tmp,build,apptainer} "$OUT/records" "$EXP/logs"
pkill -9 -u "$USER" -f '/opt/python/bin/vllm|EngineCore' 2>/dev/null || true
cp "$SIF" "$RUNTIME/vllm.sif"
APPTAINER_TMPDIR=$RUNTIME/build apptainer build --sandbox "$RUNTIME/vllm_sandbox" "$RUNTIME/vllm.sif"
cp -a "$SOURCE" "$RUNTIME/models/$DIR"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
export RUNTIME PORT_BASE SANDBOX=$RUNTIME/vllm_sandbox LOG_ROOT=$EXP/logs LOG_PREFIX=server_${SLURM_ARRAY_JOB_ID}_${TASK} MAX_MODEL_LEN=16384 MAX_NUM_SEQS=4
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/frontier/serve_one_task.sh" "$MODE" "$RUNTIME/models" "$PORT_BASE" "$EXP/logs" "$LOG_PREFIX" "$RUNTIME" "$SANDBOX" & SPID=$!
cleanup(){ kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; }
trap cleanup EXIT
for i in $(seq 0 7); do ready=0; for attempt in $(seq 1 600); do curl -fsS "http://127.0.0.1:$((PORT_BASE+i))/health" >/dev/null 2>&1 && { ready=1; break; }; kill -0 "$SPID" || exit 1; sleep 1; done; [[ $ready == 1 ]] || exit 1; done
pids=()
for i in $(seq 0 7); do
  GLOBAL=$((NODE*8+i))
  "$PY" "$PROJECT/systems/b104_visdom_reader/run_visdom.py" --data "$EXP/data/full2271_diagnostic.jsonl" --retrieval-root "$EXP/retrieval" --endpoint "http://127.0.0.1:$((PORT_BASE+i))/v1/chat/completions" --model "$MODEL" --output "$OUT" --shard-index "$GLOBAL" --num-shards "$SHARDS" --max-pixels 1003520 --generic-answer-instruction > "$EXP/logs/client_${SLURM_ARRAY_JOB_ID}_${TASK}_${i}.log" 2>&1 & pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo "$FAMILY node shard $NODE PASS"
