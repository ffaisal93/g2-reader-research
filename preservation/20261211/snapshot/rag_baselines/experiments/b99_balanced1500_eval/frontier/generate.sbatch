#!/bin/bash
#SBATCH -J b99-gen
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-9%10
#SBATCH -t 00:30:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b99_balanced1500_eval/logs/gen_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b99_balanced1500_eval/logs/gen_%A_%a.err
set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf; PROJECT=$SCRATCH/rag_baselines; EXP=$PROJECT/experiments/b99_balanced1500_eval
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python; SIF=$SCRATCH/containers/vllm-rocm7.14.1-v0.23.0.sif; DATA=$EXP/data/eval.jsonl
TASK=${TASK_OVERRIDE:-$SLURM_ARRAY_TASK_ID}
if (( TASK < 2 )); then ARM=q3_prompt_b82; KIND=prompt; FAMILY=q3; IDX=$TASK; NJOB_GROUPS=2
elif (( TASK < 5 )); then ARM=q3_trained_b82; KIND=q3trained; FAMILY=q3; IDX=$((TASK-2)); NJOB_GROUPS=3
elif (( TASK < 7 )); then ARM=q35_prompt_b82; KIND=prompt; FAMILY=q35; IDX=$((TASK-5)); NJOB_GROUPS=2
else ARM=q35_trained_b82; KIND=q35trained; FAMILY=q35; IDX=$((TASK-7)); NJOB_GROUPS=3; fi
OUT=$EXP/evaluation/$ARM; RUNTIME=/tmp/b99_${ARM}_${SLURM_JOB_ID}_${TASK}; PORT_BASE=8600
mkdir -p "$RUNTIME"/{models,home,hf,xdg,tmp,build,apptainer,endpoints} "$OUT/records" "$EXP/logs"
cp "$SIF" "$RUNTIME/vllm.sif"; APPTAINER_TMPDIR=$RUNTIME/build apptainer build --sandbox "$RUNTIME/vllm_sandbox" "$RUNTIME/vllm.sif"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
export RUNTIME PORT_BASE SANDBOX=$RUNTIME/vllm_sandbox LOG_ROOT=$EXP/logs LOG_PREFIX=gen_server_${SLURM_ARRAY_JOB_ID}_${TASK}
if [[ $KIND == prompt ]]; then
  if [[ $FAMILY == q3 ]]; then SRC=$SCRATCH/models/Qwen-Qwen3-VL-2B-Instruct; DIR=qwen3vl2b_base; MODE=visualbase; NAME=qwen3vl2b_base
  else SRC=$SCRATCH/models/Qwen-Qwen3.5-2B; DIR=qwen35_2b_base; MODE=visual35base; NAME=qwen35_2b_base; fi
  cp -a "$SRC" "$RUNTIME/models/$DIR"
  export MAX_MODEL_LEN=8192
  srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/frontier/serve_one_task.sh" "$MODE" "$RUNTIME/models" "$PORT_BASE" "$EXP/logs" "$LOG_PREFIX" "$RUNTIME" "$SANDBOX" & SERVER_PID=$!
elif [[ $KIND == q3trained ]]; then
  SRC=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/models_deploy/b47; cp -a "$SRC" "$RUNTIME/model"; export LOCAL_MODEL=$RUNTIME/model ADAPTERS=$PROJECT/experiments/b82_modular_agent/adapters
  srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest "$PROJECT/systems/b82_modular_agent/serve_modular_task.sh" > "$EXP/logs/${LOG_PREFIX}.log" 2>&1 & SERVER_PID=$!
else
  SRC=$PROJECT/training_packets/qwen35_b40_b47_optimized_20261022/outputs/delta16_base/b47/raw_merged; cp -a "$SRC" "$RUNTIME/models/direct"
  for role in search locate ground solve; do cp -a "$PROJECT/experiments/b83_qwen35_2b_live_router/merged_models/lr5e5/$role" "$RUNTIME/models/$role"; done
  srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$PROJECT/systems/b99_balanced1500_eval/serve_q35_roles.sh" & SERVER_PID=$!
fi
cleanup(){ kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }; trap cleanup EXIT
for i in $(seq 0 7); do ready=0; for attempt in $(seq 1 480); do curl -fsS "http://127.0.0.1:$((PORT_BASE+i))/health" >/dev/null 2>&1 && { ready=1; break; }; kill -0 "$SERVER_PID" || exit 1; sleep 1; done; [[ $ready == 1 ]] || exit 1; done
pids=(); TOTAL=$((NJOB_GROUPS*8))
for i in $(seq 0 7); do
  SHARD=$((IDX*8+i)); LOG=$EXP/logs/gen_client_${SLURM_ARRAY_JOB_ID}_${TASK}_${i}.log
  if [[ $KIND == prompt ]]; then
    EP=http://127.0.0.1:$((PORT_BASE+i))/v1/chat/completions; printf '{"direct":"%s","search":"%s","locate":"%s","ground":"%s","solve":"%s"}\n' "$EP" "$EP" "$EP" "$EP" "$EP" > "$RUNTIME/endpoints/$i.json"
    "$PY" "$PROJECT/experiments/b83_qwen35_2b_live_router/scripts/run_b82_full.py" --data "$DATA" --endpoint-map "$RUNTIME/endpoints/$i.json" --output "$OUT" --model-name "$NAME" --shard-index "$SHARD" --num-shards "$TOTAL" > "$LOG" 2>&1 &
  elif [[ $KIND == q3trained ]]; then
    "$PY" "$PROJECT/systems/b82_modular_agent/run_selected_agent.py" --data "$DATA" --endpoint "http://127.0.0.1:$((PORT_BASE+i))/v1/chat/completions" --output "$OUT" --shard-index "$SHARD" --num-shards "$TOTAL" > "$LOG" 2>&1 &
  else
    if (( i % 2 == 0 )); then D=0; G=3; S=4; else D=5; G=6; S=7; fi
    cat > "$RUNTIME/endpoints/$i.json" <<EOF
{"direct":"http://127.0.0.1:$((PORT_BASE+D))/v1/chat/completions","search":"http://127.0.0.1:$((PORT_BASE+1))/v1/chat/completions","locate":"http://127.0.0.1:$((PORT_BASE+2))/v1/chat/completions","ground":"http://127.0.0.1:$((PORT_BASE+G))/v1/chat/completions","solve":"http://127.0.0.1:$((PORT_BASE+S))/v1/chat/completions"}
EOF
    "$PY" "$PROJECT/experiments/b83_qwen35_2b_live_router/scripts/run_b82_full.py" --data "$DATA" --endpoint-map "$RUNTIME/endpoints/$i.json" --output "$OUT" --shard-index "$SHARD" --num-shards "$TOTAL" > "$LOG" 2>&1 &
  fi
  pids+=("$!")
done
for p in "${pids[@]}"; do wait "$p"; done
echo "$ARM generation shard PASS"
