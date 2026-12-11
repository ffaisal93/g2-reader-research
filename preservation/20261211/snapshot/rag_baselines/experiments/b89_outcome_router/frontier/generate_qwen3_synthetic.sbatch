#!/bin/bash
#SBATCH -J b89-q3-synth
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH --array=0-4%5
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b89_outcome_router/logs/q3_synth_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b89_outcome_router/logs/q3_synth_%A_%a.err
set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf; PROJECT=$SCRATCH/rag_baselines
SYSTEM=$PROJECT/systems/b82_modular_agent; EXP=$PROJECT/experiments/b89_outcome_router
SOURCE_MODEL=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/models_deploy/b47
ADAPTERS=$PROJECT/experiments/b82_modular_agent/adapters; DATA=$EXP/data/synthetic_validated.jsonl
OUTPUT=$EXP/outcomes_synthetic/qwen3; SIF=$SCRATCH/containers/vllm-rocm7.14.1-v0.23.0.sif
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python
RUNTIME=/tmp/b89_q3_synth_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}; PORT_BASE=8800
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,build,apptainer} "$OUTPUT/records" "$EXP/logs"
cp -a "$SOURCE_MODEL" "$RUNTIME/model"; cp "$SIF" "$RUNTIME/vllm.sif"
APPTAINER_TMPDIR=$RUNTIME/build apptainer build --sandbox "$RUNTIME/vllm_sandbox" "$RUNTIME/vllm.sif"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp
export APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
export RUNTIME LOCAL_MODEL=$RUNTIME/model SANDBOX=$RUNTIME/vllm_sandbox PORT_BASE ADAPTERS
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest "$SYSTEM/serve_modular_task.sh" \
  > "$EXP/logs/q3_synth_servers_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1 & SERVER_PID=$!
cleanup(){ kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }; trap cleanup EXIT
for i in $(seq 0 7); do ready=0; for attempt in $(seq 1 600); do
  curl -fsS "http://127.0.0.1:$((PORT_BASE+i))/health" >/dev/null 2>&1 && { ready=1; break; }
  kill -0 "$SERVER_PID" 2>/dev/null || exit 1; sleep 1; done; [ "$ready" -eq 1 ] || exit 1; done
pids=(); for i in $(seq 0 7); do shard=$((SLURM_ARRAY_TASK_ID*8+i));
  "$PY" "$SYSTEM/run_selected_agent.py" --data "$DATA" --endpoint "http://127.0.0.1:$((PORT_BASE+i))/v1/chat/completions" \
    --output "$OUTPUT" --shard-index "$shard" --num-shards 40 > "$EXP/logs/q3_synth_client_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${i}.log" 2>&1 & pids+=("$!"); done
for pid in "${pids[@]}"; do wait "$pid"; done
echo "Qwen3 synthetic shard PASS"
