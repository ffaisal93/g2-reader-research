#!/bin/bash
#SBATCH -J b94-b90-cand
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-1%2
#SBATCH -t 00:30:00
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b94_2b_candidate_selector/logs/candidates_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b94_2b_candidate_selector/logs/candidates_%A_%a.err
set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf; PROJECT=$SCRATCH/rag_baselines
EXP=$PROJECT/experiments/b94_2b_candidate_selector; PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python
SIF=$SCRATCH/containers/vllm-rocm7.14.1-v0.23.0.sif; DATA=$EXP/data/b90_current.jsonl
FAMILIES=(qwen3 qwen35); FAMILY=${FAMILIES[$SLURM_ARRAY_TASK_ID]}; OUTPUT=$EXP/b90_candidates/$FAMILY
RUNTIME=/tmp/b94_b90_${FAMILY}_${SLURM_JOB_ID}; mkdir -p "$RUNTIME"/{models,home,hf,xdg,tmp,build,apptainer} "$OUTPUT/records" "$EXP/logs"
cp "$SIF" "$RUNTIME/vllm.sif"; APPTAINER_TMPDIR=$RUNTIME/build apptainer build --sandbox "$RUNTIME/vllm_sandbox" "$RUNTIME/vllm.sif"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
export APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp RUNTIME SANDBOX=$RUNTIME/vllm_sandbox
if [[ "$FAMILY" == qwen3 ]]; then
  SOURCE_MODEL=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/models_deploy/b47
  ADAPTERS=$PROJECT/experiments/b82_modular_agent/adapters; PORT_BASE=9500
  cp -a "$SOURCE_MODEL" "$RUNTIME/model"; export LOCAL_MODEL=$RUNTIME/model ADAPTERS PORT_BASE
  srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest "$PROJECT/systems/b82_modular_agent/serve_modular_task.sh" \
    > "$EXP/logs/candidate_servers_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1 & SERVER_PID=$!
  cleanup(){ kill "$SERVER_PID" 2>/dev/null||true;wait "$SERVER_PID" 2>/dev/null||true;};trap cleanup EXIT
  for i in $(seq 0 7);do for try in $(seq 1 600);do curl -fsS "http://127.0.0.1:$((PORT_BASE+i))/health" >/dev/null 2>&1&&break;kill -0 "$SERVER_PID"||exit 1;sleep 1;done;done
  pids=();for i in $(seq 0 7);do "$PY" "$PROJECT/systems/b82_modular_agent/run_selected_agent.py" --data "$DATA" \
    --endpoint "http://127.0.0.1:$((PORT_BASE+i))/v1/chat/completions" --output "$OUTPUT" --shard-index "$i" --num-shards 8 \
    > "$EXP/logs/candidate_client_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${i}.log" 2>&1 & pids+=("$!");done
else
  BASE=$PROJECT/training_packets/qwen35_b40_b47_optimized_20261022/outputs/delta16_base/b47/raw_merged
  ROLE_ROOT=$PROJECT/experiments/b83_qwen35_2b_live_router/merged_models/lr5e5; PORT_BASE=9600
  cp -a "$BASE" "$RUNTIME/models/direct";for role in search locate ground solve;do cp -a "$ROLE_ROOT/$role" "$RUNTIME/models/$role";done
  export PORT_BASE LOG_ROOT=$EXP/logs LOG_PREFIX=candidate_server_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
  srun --ntasks=5 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$PROJECT/experiments/b83_qwen35_2b_live_router/frontier/serve_role.sh" & SERVER_PID=$!
  cleanup(){ kill "$SERVER_PID" 2>/dev/null||true;wait "$SERVER_PID" 2>/dev/null||true;};trap cleanup EXIT
  for i in $(seq 0 4);do for try in $(seq 1 600);do curl -fsS "http://127.0.0.1:$((PORT_BASE+i))/health" >/dev/null 2>&1&&break;kill -0 "$SERVER_PID"||exit 1;sleep 1;done;done
  cat > "$RUNTIME/endpoints.json" <<EOF
{"direct":"http://127.0.0.1:9600/v1/chat/completions","search":"http://127.0.0.1:9601/v1/chat/completions","locate":"http://127.0.0.1:9602/v1/chat/completions","ground":"http://127.0.0.1:9603/v1/chat/completions","solve":"http://127.0.0.1:9604/v1/chat/completions"}
EOF
  pids=();for i in $(seq 0 7);do "$PY" "$PROJECT/experiments/b83_qwen35_2b_live_router/scripts/run_b82_full.py" --data "$DATA" \
    --endpoint-map "$RUNTIME/endpoints.json" --output "$OUTPUT" --shard-index "$i" --num-shards 8 \
    > "$EXP/logs/candidate_client_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${i}.log" 2>&1 & pids+=("$!");done
fi
for pid in "${pids[@]}";do wait "$pid";done
echo "$FAMILY candidate snapshot PASS"
