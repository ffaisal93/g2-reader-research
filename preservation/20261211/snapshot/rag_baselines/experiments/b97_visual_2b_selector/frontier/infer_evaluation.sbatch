#!/bin/bash
#SBATCH -J b97-vis-eval
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-1%2
#SBATCH -t 00:20:00
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b97_visual_2b_selector/logs/eval_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b97_visual_2b_selector/logs/eval_%A_%a.err

set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf; PROJECT=$SCRATCH/rag_baselines
EXP=${EXP_OVERRIDE:-$PROJECT/experiments/b97_visual_2b_selector}; SYSTEM=$PROJECT/systems/b94_2b_candidate_selector
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python; SIF=$SCRATCH/containers/vllm-rocm7.14.1-v0.23.0.sif
FAMILIES=(qwen3 qwen35); FAMILY=${FAMILIES[$SLURM_ARRAY_TASK_ID]}; MODEL=$EXP/merged/$FAMILY
if [[ "$FAMILY" == qwen3 ]]; then
  DATA=$PROJECT/experiments/b82_modular_agent/evaluation/complete1514_selected/records
else
  DATA=$PROJECT/experiments/b83_qwen35_2b_live_router/evaluation/complete1514/lr5e5/b82/records
fi
TAXONOMY=$PROJECT/experiments/b88_taxonomy_router/results/$FAMILY/models
RUNTIME=/tmp/b94_eval_${FAMILY}_${SLURM_JOB_ID}; PORT_BASE=9400
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,build,apptainer} "$EXP/evaluation/$FAMILY" "$EXP/logs"
cp -a "$MODEL" "$RUNTIME/model"; cp "$SIF" "$RUNTIME/vllm.sif"
APPTAINER_TMPDIR=$RUNTIME/build apptainer build --sandbox "$RUNTIME/vllm_sandbox" "$RUNTIME/vllm.sif"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$SYSTEM:$PROJECT
export APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp
export RUNTIME LOCAL_MODEL=$RUNTIME/model SANDBOX=$RUNTIME/vllm_sandbox PORT_BASE
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest "$SYSTEM/serve_replicas.sh" \
  > "$EXP/logs/eval_servers_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1 & SERVER_PID=$!
cleanup(){ kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }; trap cleanup EXIT
for i in $(seq 0 7); do ready=0; for attempt in $(seq 1 600); do
  curl -fsS "http://127.0.0.1:$((PORT_BASE+i))/health" >/dev/null 2>&1 && { ready=1; break; }
  kill -0 "$SERVER_PID" 2>/dev/null || exit 1; sleep 1; done; [[ "$ready" == 1 ]] || exit 1; done
pids=(); for i in $(seq 0 7); do
  "$PY" "$SYSTEM/infer_selector.py" --family "$FAMILY" --mode evaluation --data "$DATA" \
    --taxonomy-models "$TAXONOMY" --visual --max-pixels 250880 --metadata "$PROJECT/experiments/b82_modular_agent/data/complete1514.jsonl" --output "$EXP/evaluation/$FAMILY" \
    --endpoint "http://127.0.0.1:$((PORT_BASE+i))/v1/chat/completions" \
    --shard-index "$i" --num-shards 8 --workers 2 \
    > "$EXP/logs/eval_client_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${i}.log" 2>&1 & pids+=("$!");
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo "$FAMILY evaluation inference PASS"
