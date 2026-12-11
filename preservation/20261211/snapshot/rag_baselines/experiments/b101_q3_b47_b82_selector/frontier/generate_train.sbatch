#!/bin/bash
#SBATCH -J b101-gen
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-2%3
#SBATCH -t 00:30:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b101_q3_b47_b82_selector/logs/gen_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b101_q3_b47_b82_selector/logs/gen_%A_%a.err
set -euo pipefail
S=/lustre/orion/lrn088/scratch/faisalf
P=$S/rag_baselines
E=$P/experiments/b101_q3_b47_b82_selector
PY=$S/multilingual_uncertainty/.venv/bin/python
SIF=$S/containers/vllm-rocm7.14.1-v0.23.0.sif
DATA=$P/experiments/b100_q35_base_b82_selector/data/train.jsonl
OUT=$E/evaluation/q3_b82_train
TASK=${TASK_OVERRIDE:-$SLURM_ARRAY_TASK_ID}
R=/tmp/b101_gen_${SLURM_JOB_ID}_${TASK}
PORT_BASE=8600
mkdir -p "$R"/{home,hf,xdg,tmp,build,apptainer} "$OUT/records" "$E/logs"
cp "$SIF" "$R/vllm.sif"
APPTAINER_TMPDIR=$R/build apptainer build --sandbox "$R/sandbox" "$R/vllm.sif"
cp -a "$P/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/models_deploy/b47" "$R/model"
export HOME=$R/home HF_HOME=$R/hf XDG_CACHE_HOME=$R/xdg TMPDIR=$R/tmp
export APPTAINER_CACHEDIR=$R/apptainer APPTAINER_TMPDIR=$R/tmp
export PYTHONPATH=$P LOCAL_MODEL=$R/model ADAPTERS=$P/experiments/b82_modular_agent/adapters RUNTIME=$R SANDBOX=$R/sandbox
export PORT_BASE LOG_ROOT=$E/logs LOG_PREFIX=gen_server_${SLURM_ARRAY_JOB_ID}_${TASK}
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest \
  "$P/systems/b82_modular_agent/serve_modular_task.sh" > "$E/logs/${LOG_PREFIX}.log" 2>&1 & SPID=$!
cleanup(){ kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; }
trap cleanup EXIT
for i in $(seq 0 7); do
  ready=0
  for z in $(seq 1 480); do
    curl -fsS "http://127.0.0.1:$((PORT_BASE+i))/health" >/dev/null 2>&1 && { ready=1; break; }
    kill -0 "$SPID" || exit 1
    sleep 1
  done
  [[ $ready == 1 ]] || exit 1
done
pids=()
for i in $(seq 0 7); do
  shard=$((TASK*8+i))
  "$PY" "$P/systems/b82_modular_agent/run_selected_agent.py" \
    --data "$DATA" --endpoint "http://127.0.0.1:$((PORT_BASE+i))/v1/chat/completions" \
    --output "$OUT" --shard-index "$shard" --num-shards 24 \
    > "$E/logs/gen_client_${SLURM_ARRAY_JOB_ID}_${TASK}_${i}.log" 2>&1 &
  pids+=("$!")
done
for p in "${pids[@]}"; do wait "$p"; done
echo "q3 B47/B82 training candidates PASS"
