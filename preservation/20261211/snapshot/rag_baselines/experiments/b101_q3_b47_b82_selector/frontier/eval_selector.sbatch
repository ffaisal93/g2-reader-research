#!/bin/bash
#SBATCH -J b101-eval
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b101_q3_b47_b82_selector/logs/eval_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b101_q3_b47_b82_selector/logs/eval_%j.err
set -euo pipefail
S=/lustre/orion/lrn088/scratch/faisalf; P=$S/rag_baselines; E=$P/experiments/b101_q3_b47_b82_selector
B=$P/experiments/b99_balanced1500_eval; SYS=$P/systems/b94_2b_candidate_selector; NEW=$P/systems/b101_q3_b47_b82_selector
PY=$S/multilingual_uncertainty/.venv/bin/python; SIF=$S/containers/vllm-rocm7.14.1-v0.23.0.sif
R=/tmp/b101_eval_${SLURM_JOB_ID}; PORT_BASE=8700
mkdir -p "$R"/{home,hf,xdg,tmp,build,apptainer} "$E/selector/validation_predictions" "$E/selector/eval_predictions"
cp -a "$E/selector/merged" "$R/model"; cp "$SIF" "$R/vllm.sif"
APPTAINER_TMPDIR=$R/build apptainer build --sandbox "$R/sandbox" "$R/vllm.sif"
export HOME=$R/home HF_HOME=$R/hf XDG_CACHE_HOME=$R/xdg TMPDIR=$R/tmp APPTAINER_CACHEDIR=$R/apptainer APPTAINER_TMPDIR=$R/tmp
export PYTHONPATH=$SYS:$NEW:$P RUNTIME=$R LOCAL_MODEL=$R/model SANDBOX=$R/sandbox PORT_BASE
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest "$SYS/serve_replicas.sh" > "$E/logs/eval_servers_${SLURM_JOB_ID}.log" 2>&1 & SPID=$!
cleanup(){ kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; }; trap cleanup EXIT
for i in $(seq 0 7); do
  for z in $(seq 1 480); do curl -fsS "http://127.0.0.1:$((PORT_BASE+i))/health" >/dev/null 2>&1 && break; kill -0 "$SPID" || exit 1; sleep 1; done
done
pids=()
for i in $(seq 0 7); do
  "$PY" "$SYS/infer_selector.py" --family qwen3 --mode validation \
    --data "$E/selector/data/validation.jsonl" --output "$E/selector/validation_predictions" \
    --endpoint "http://127.0.0.1:$((PORT_BASE+i))/v1/chat/completions" --shard-index "$i" --num-shards 8 --workers 4 \
    > "$E/logs/val_client_${i}.log" 2>&1 & pids+=("$!")
done
for p in "${pids[@]}"; do wait "$p"; done
pids=()
for i in $(seq 0 7); do
  "$PY" "$NEW/infer_pairs.py" --data "$E/evaluation/eval_pairs" --output "$E/selector/eval_predictions" \
    --endpoint "http://127.0.0.1:$((PORT_BASE+i))/v1/chat/completions" --shard-index "$i" --num-shards 8 --workers 4 \
    > "$E/logs/eval_client_${i}.log" 2>&1 & pids+=("$!")
done
for p in "${pids[@]}"; do wait "$p"; done
"$PY" "$NEW/calibrate_apply.py" --experiment "$E" --b99 "$B"
