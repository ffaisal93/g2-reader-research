#!/bin/bash
#SBATCH -J b108-recover
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:10:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b108_visual_priority_b82_vt_q3_2271/logs/recover_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b108_visual_priority_b82_vt_q3_2271/logs/recover_%j.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$ROOT/rag_baselines
SOURCE=$PROJECT/experiments/b107_shared_search_b82_vt_q3_2271/evaluation/records
EXP=$PROJECT/experiments/b108_visual_priority_b82_vt_q3_2271
PY=$ROOT/multilingual_uncertainty/.venv/bin/python
SIF=$ROOT/containers/vllm-rocm7.14.1-v0.23.0.sif
RUNTIME=/tmp/b108_recover_${SLURM_JOB_ID}
PORT_BASE=$((22000 + (SLURM_JOB_ID % 500)*4))
mkdir -p "$RUNTIME"/{models,home,hf,xdg,tmp,build,apptainer} "$EXP/evaluation/records" "$EXP/logs"
pkill -9 -u "$USER" -f '/opt/python/bin/vllm|EngineCore' 2>/dev/null || true
cp "$SIF" "$RUNTIME/vllm.sif"
APPTAINER_TMPDIR=$RUNTIME/build apptainer build --sandbox "$RUNTIME/vllm_sandbox" "$RUNTIME/vllm.sif"
cp -a "$ROOT/models/Qwen-Qwen3-VL-2B-Instruct" "$RUNTIME/models/qwen3vl2b_base"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
export RUNTIME PORT_BASE SANDBOX=$RUNTIME/vllm_sandbox LOG_ROOT=$EXP/logs LOG_PREFIX=recover_server_${SLURM_JOB_ID} MAX_MODEL_LEN=16384 MAX_NUM_SEQS=4
srun --ntasks=4 --gpus-per-task=1 --cpus-per-task=14 --gpu-bind=closest bash "$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/frontier/serve_one_task.sh" visualbase "$RUNTIME/models" "$PORT_BASE" "$EXP/logs" "$LOG_PREFIX" "$RUNTIME" "$SANDBOX" & SPID=$!
cleanup(){ kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; }
trap cleanup EXIT
for i in $(seq 0 3); do ready=0; for attempt in $(seq 1 480); do curl -fsS "http://127.0.0.1:$((PORT_BASE+i))/health" >/dev/null 2>&1 && { ready=1; break; }; kill -0 "$SPID" || exit 1; sleep 1; done; [[ $ready == 1 ]] || exit 1; done
pids=()
for shard in $(seq 0 7); do
  endpoint=$((shard % 4))
  "$PY" "$PROJECT/systems/b105_prompt_b82_vt/rerun_visual_priority_solve.py" --input "$SOURCE" --endpoint "http://127.0.0.1:$((PORT_BASE+endpoint))/v1/chat/completions" --model qwen3vl2b_base --output "$EXP/evaluation/records" --shard-index "$shard" --num-shards 64 > "$EXP/logs/recover_client_${SLURM_JOB_ID}_${shard}.log" 2>&1 & pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
test "$(find "$EXP/evaluation/records" -name '*.json' | wc -l)" -eq 2271
echo "recovery PASS"
