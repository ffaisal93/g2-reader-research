#!/bin/bash
#SBATCH -J b112tr-gen
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-3%4
#SBATCH -t 00:30:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b112_planned_b47_vt_2271/logs/trained_gen_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b112_planned_b47_vt_2271/logs/trained_gen_%A_%a.err
set -euo pipefail
: "${FAMILY:?submit with --export=ALL,FAMILY=q3 or q35}"
[[ "$FAMILY" == q3 || "$FAMILY" == q35 ]]
ROOT=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b112_planned_b47_vt_2271
PY=$ROOT/multilingual_uncertainty/.venv/bin/python
SIF=$ROOT/containers/vllm-rocm7.14.1-v0.23.0.sif
TASK=$SLURM_ARRAY_TASK_ID
RUNTIME=/tmp/b112tr_${FAMILY}_${SLURM_JOB_ID}_${TASK}
PORT_BASE=$((18000 + (SLURM_JOB_ID % 1100)*8))
if [[ "$FAMILY" == q3 ]]; then
  SOURCE=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/models_deploy/b47
  MODEL=qwen3vl2b_base; MODE=visualbase
  PLANS=$PROJECT/experiments/b108_trained_b82_vt_q3_2271/evaluation/records
else
  SOURCE=$PROJECT/training_packets/qwen35_b40_b47_optimized_20261022/outputs/delta16_base/b47/raw_merged
  MODEL=qwen35_2b_base; MODE=visual35base
  PLANS=$PROJECT/experiments/b108_trained_b82_vt_q35_2271/evaluation/records
fi
OUTPUT=$EXP/evaluation/${FAMILY}_trained_b82/records
EXTRA=()
[[ "$FAMILY" == q35 ]] && EXTRA=(--concise-readers --reader-tokens 192 --fusion-tokens 192)
mkdir -p "$RUNTIME"/{models,home,hf,xdg,tmp,build,apptainer} "$OUTPUT" "$EXP/logs"
pkill -9 -u "$USER" -f '/opt/python/bin/vllm|EngineCore' 2>/dev/null || true
cp "$SIF" "$RUNTIME/vllm.sif"
APPTAINER_TMPDIR=$RUNTIME/build apptainer build --sandbox "$RUNTIME/vllm_sandbox" "$RUNTIME/vllm.sif"
cp -a "$SOURCE" "$RUNTIME/models/$MODEL"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp
export APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
export RUNTIME PORT_BASE SANDBOX=$RUNTIME/vllm_sandbox LOG_ROOT=$EXP/logs LOG_PREFIX=${FAMILY}_trained_server_${SLURM_ARRAY_JOB_ID}_${TASK} MAX_MODEL_LEN=16384 MAX_NUM_SEQS=4
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/frontier/serve_one_task.sh" "$MODE" "$RUNTIME/models" "$PORT_BASE" "$EXP/logs" "$LOG_PREFIX" "$RUNTIME" "$SANDBOX" & SPID=$!
trap 'kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true' EXIT
for i in $(seq 0 7); do ready=0; for attempt in $(seq 1 600); do curl -fsS "http://127.0.0.1:$((PORT_BASE+i))/health" >/dev/null 2>&1 && { ready=1; break; }; kill -0 "$SPID" || exit 1; sleep 1; done; [[ $ready == 1 ]] || exit 1; done
pids=()
for i in $(seq 0 7); do
  GLOBAL=$((TASK*8+i))
  "$PY" "$PROJECT/systems/b112_planned_b47_vt/run.py" \
    --data "$PROJECT/experiments/b104_visdom_reader_2271/data/full2271_diagnostic.jsonl" \
    --plans "$PLANS" --original-retrieval-root "$PROJECT/experiments/b104_visdom_reader_2271/retrieval" \
    --endpoint "http://127.0.0.1:$((PORT_BASE+i))/v1/chat/completions" --model "$MODEL" \
    --output "$OUTPUT" --shard-index "$GLOBAL" --num-shards 32 --include-b82-visual-evidence "${EXTRA[@]}" \
    > "$EXP/logs/${FAMILY}_trained_client_${SLURM_ARRAY_JOB_ID}_${TASK}_${i}.log" 2>&1 & pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo "B112 trained-B82 $FAMILY shard $TASK PASS"
