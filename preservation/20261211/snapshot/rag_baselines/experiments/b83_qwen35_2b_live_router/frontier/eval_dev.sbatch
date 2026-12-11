#!/bin/bash
#SBATCH -J q35-b82-dev
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-1%2
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b83_qwen35_2b_live_router/logs/dev-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b83_qwen35_2b_live_router/logs/dev-%A_%a.err

set -euo pipefail
BANKS=(lr1e5 lr5e5); BANK=${BANKS[$SLURM_ARRAY_TASK_ID]}
SCRATCH=/lustre/orion/lrn088/scratch/faisalf; PROJECT=$SCRATCH/rag_baselines
EXP=$PROJECT/experiments/b83_qwen35_2b_live_router
BASE=$PROJECT/training_packets/qwen35_b40_b47_optimized_20261022/outputs/delta16_base/b47/raw_merged
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python; SIF=$SCRATCH/containers/vllm-rocm7.14.1-v0.23.0.sif
DATA=$EXP/data/dev150.jsonl; RUNTIME=/tmp/q35_b83_dev_${BANK}_${SLURM_JOB_ID}; PORT_BASE=9000
mkdir -p "$RUNTIME"/{models,home,hf,xdg,tmp,build,apptainer} "$EXP/logs" \
  "$EXP/evaluation/dev150/$BANK/b82/records" "$EXP/evaluation/dev150/$BANK/b83/records"
cp -a "$BASE" "$RUNTIME/models/direct"
for role in search locate ground solve; do test -s "$EXP/merged_models/$BANK/$role/model.safetensors"; cp -a "$EXP/merged_models/$BANK/$role" "$RUNTIME/models/$role"; done
cp "$SIF" "$RUNTIME/vllm.sif"; APPTAINER_TMPDIR=$RUNTIME/build apptainer build --sandbox "$RUNTIME/vllm_sandbox" "$RUNTIME/vllm.sif"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp
export APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT
export RUNTIME PORT_BASE SANDBOX=$RUNTIME/vllm_sandbox LOG_ROOT=$EXP/logs LOG_PREFIX=dev_server_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
srun --ntasks=5 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$EXP/frontier/serve_role.sh" & SERVER_PID=$!
cleanup(){ kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }; trap cleanup EXIT
for i in $(seq 0 4); do for attempt in $(seq 1 480); do curl -fsS "http://127.0.0.1:$((PORT_BASE+i))/health" >/dev/null 2>&1 && break; kill -0 "$SERVER_PID" || exit 1; sleep 1; done; done
cat > "$RUNTIME/endpoints.json" <<EOF
{"direct":"http://127.0.0.1:9000/v1/chat/completions","search":"http://127.0.0.1:9001/v1/chat/completions","locate":"http://127.0.0.1:9002/v1/chat/completions","ground":"http://127.0.0.1:9003/v1/chat/completions","solve":"http://127.0.0.1:9004/v1/chat/completions"}
EOF
pids=(); for i in $(seq 0 7); do "$PY" "$EXP/scripts/run_dev_b82_b83.py" --data "$DATA" --endpoint-map "$RUNTIME/endpoints.json" \
  --b82-output "$EXP/evaluation/dev150/$BANK/b82" --b83-output "$EXP/evaluation/dev150/$BANK/b83" --shard-index "$i" --num-shards 8 \
  > "$EXP/logs/dev_client_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${i}.log" 2>&1 & pids+=("$!"); done
for pid in "${pids[@]}"; do wait "$pid"; done
test "$(find "$EXP/evaluation/dev150/$BANK/b82/records" -name '*.json' | wc -l)" -eq 150
test "$(find "$EXP/evaluation/dev150/$BANK/b83/records" -name '*.json' | wc -l)" -eq 150
echo "$BANK dev PASS"
