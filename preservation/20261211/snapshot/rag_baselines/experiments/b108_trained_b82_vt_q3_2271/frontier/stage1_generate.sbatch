#!/bin/bash
#SBATCH -J b108tq3-gen
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-7%8
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b108_trained_b82_vt_q3_2271/logs/gen_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b108_trained_b82_vt_q3_2271/logs/gen_%A_%a.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b108_trained_b82_vt_q3_2271
PY=$ROOT/multilingual_uncertainty/.venv/bin/python
SIF=$ROOT/containers/vllm-rocm7.14.1-v0.23.0.sif
TASK=$SLURM_ARRAY_TASK_ID
RUNTIME=/tmp/b108tq3_${SLURM_JOB_ID}_${TASK}
PORT_BASE=$((26000 + (SLURM_JOB_ID % 500)*8))
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,build,apptainer} "$EXP/evaluation/records" "$EXP/logs"
pkill -9 -u "$USER" -f '/opt/python/bin/vllm|EngineCore' 2>/dev/null || true
cp "$SIF" "$RUNTIME/vllm.sif"
APPTAINER_TMPDIR=$RUNTIME/build apptainer build --sandbox "$RUNTIME/vllm_sandbox" "$RUNTIME/vllm.sif"
cp -a "$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/models_deploy/b47" "$RUNTIME/model"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
export RUNTIME PORT_BASE SANDBOX=$RUNTIME/vllm_sandbox LOCAL_MODEL=$RUNTIME/model ADAPTERS=$PROJECT/experiments/b82_modular_agent/adapters
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest "$PROJECT/systems/b82_modular_agent/serve_modular_task.sh" > "$EXP/logs/server_${SLURM_ARRAY_JOB_ID}_${TASK}.log" 2>&1 & SPID=$!
cleanup(){ kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; }
trap cleanup EXIT
for i in $(seq 0 7); do ready=0; for attempt in $(seq 1 480); do curl -fsS "http://127.0.0.1:$((PORT_BASE+i))/health" >/dev/null 2>&1 && { ready=1; break; }; kill -0 "$SPID" || exit 1; sleep 1; done; [[ $ready == 1 ]] || exit 1; done
pids=()
for i in $(seq 0 7); do
  SHARD=$((TASK*8+i)); EP="http://127.0.0.1:$((PORT_BASE+i))/v1/chat/completions"
  "$PY" "$PROJECT/systems/b105_prompt_b82_vt/run_shared_search.py" --data "$EXP/data/input.jsonl" --retrieval "$EXP/retrieval/search_retrieval.jsonl" --endpoint "$EP" --model solve --text-model ground --solve-model solve --output "$EXP/evaluation/records" --shard-index "$SHARD" --num-shards 64 --visual-priority > "$EXP/logs/client_${SLURM_ARRAY_JOB_ID}_${TASK}_${i}.log" 2>&1 & pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo "trained q3 shard $TASK PASS"
