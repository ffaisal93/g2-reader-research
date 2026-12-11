#!/bin/bash
#SBATCH -J b103-select
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b103_q3_b47_prompt_b82_selector/logs/select_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b103_q3_b47_prompt_b82_selector/logs/select_%j.err

set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
EXP=$PROJECT/experiments/b103_q3_b47_prompt_b82_selector
SYSTEM=$PROJECT/systems/b94_2b_candidate_selector
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python
SIF=$SCRATCH/containers/vllm-rocm7.14.1-v0.23.0.sif
MODEL=$PROJECT/experiments/b94_2b_candidate_selector/merged/qwen3
TAX=$PROJECT/experiments/b88_taxonomy_router/results/qwen3/models
RUNTIME=/tmp/b103_selector_${SLURM_JOB_ID}
PORT_BASE=8700
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,build,apptainer} "$EXP"/{selector,logs}
cp -a "$MODEL" "$RUNTIME/model"
cp "$SIF" "$RUNTIME/vllm.sif"
APPTAINER_TMPDIR=$RUNTIME/build apptainer build --sandbox "$RUNTIME/vllm_sandbox" "$RUNTIME/vllm.sif"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp
export APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONPATH=$SYSTEM:$PROJECT
export RUNTIME LOCAL_MODEL=$RUNTIME/model SANDBOX=$RUNTIME/vllm_sandbox PORT_BASE
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest "$SYSTEM/serve_replicas.sh" > "$EXP/logs/servers_${SLURM_JOB_ID}.log" 2>&1 & SPID=$!
cleanup(){ kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; }
trap cleanup EXIT
for i in $(seq 0 7); do
  ready=0
  for attempt in $(seq 1 480); do
    curl -fsS http://127.0.0.1:$((PORT_BASE+i))/health >/dev/null 2>&1 && { ready=1; break; }
    kill -0 "$SPID" || exit 1
    sleep 1
  done
  [[ $ready == 1 ]] || exit 1
done
pids=()
for i in $(seq 0 7); do
  "$PY" "$SYSTEM/infer_selector.py" \
    --family qwen3 --mode evaluation --data "$EXP/traces" \
    --taxonomy-models "$TAX" --output "$EXP/selector" \
    --endpoint http://127.0.0.1:$((PORT_BASE+i))/v1/chat/completions \
    --shard-index "$i" --num-shards 8 --workers 8 \
    > "$EXP/logs/client_${SLURM_JOB_ID}_${i}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
test "$(find "$EXP/selector" -maxdepth 1 -name '*.json' | wc -l)" -eq 2271
"$PY" "$PROJECT/systems/b103_q3_b47_prompt_selector/summarize.py" \
  --project "$PROJECT" \
  --b102 "$PROJECT/experiments/b102_full_visdombench_2271" \
  --experiment "$EXP"
echo "b103 selector PASS"
