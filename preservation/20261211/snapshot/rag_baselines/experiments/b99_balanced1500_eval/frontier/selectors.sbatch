#!/bin/bash
#SBATCH -J b99-select
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-1%2
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b99_balanced1500_eval/logs/selector_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b99_balanced1500_eval/logs/selector_%A_%a.err
set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf;PROJECT=$SCRATCH/rag_baselines;EXP=$PROJECT/experiments/b99_balanced1500_eval;SYSTEM=$PROJECT/systems/b94_2b_candidate_selector;PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python;SIF=$SCRATCH/containers/vllm-rocm7.14.1-v0.23.0.sif
if (( SLURM_ARRAY_TASK_ID==0 )); then FAMILY=qwen3; SHORT=q3; MODEL=$PROJECT/experiments/b94_2b_candidate_selector/merged/qwen3; TRACE=$EXP/evaluation/q3_trained_b82/records; TAX=$PROJECT/experiments/b88_taxonomy_router/results/qwen3/models
else FAMILY=qwen35; SHORT=q35; MODEL=$PROJECT/experiments/b96_balanced_2b_selector/merged/qwen35; TRACE=$EXP/evaluation/q35_trained_b82/records; TAX=$PROJECT/experiments/b88_taxonomy_router/results/qwen35/models;fi
OUT=$EXP/evaluation/${SHORT}_selector;RUNTIME=/tmp/b99_selector_${SHORT}_${SLURM_JOB_ID};PORT_BASE=8700
test "$(find "$TRACE" -name '*.json'|wc -l)" -eq 1500
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,build,apptainer} "$OUT" "$EXP/logs";cp -a "$MODEL" "$RUNTIME/model";cp "$SIF" "$RUNTIME/vllm.sif";APPTAINER_TMPDIR=$RUNTIME/build apptainer build --sandbox "$RUNTIME/vllm_sandbox" "$RUNTIME/vllm.sif"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONPATH=$SYSTEM:$PROJECT RUNTIME LOCAL_MODEL=$RUNTIME/model SANDBOX=$RUNTIME/vllm_sandbox PORT_BASE
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest "$SYSTEM/serve_replicas.sh" > "$EXP/logs/selector_servers_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1 & SPID=$!;cleanup(){ kill "$SPID" 2>/dev/null||true;wait "$SPID" 2>/dev/null||true;};trap cleanup EXIT
for i in $(seq 0 7);do for z in $(seq 1 480);do curl -fsS http://127.0.0.1:$((PORT_BASE+i))/health >/dev/null 2>&1&&break;kill -0 "$SPID"||exit 1;sleep 1;done;done
pids=();for i in $(seq 0 7);do "$PY" "$SYSTEM/infer_selector.py" --family "$FAMILY" --mode evaluation --data "$TRACE" --taxonomy-models "$TAX" --output "$OUT" --endpoint http://127.0.0.1:$((PORT_BASE+i))/v1/chat/completions --shard-index "$i" --num-shards 8 --workers 4 > "$EXP/logs/selector_client_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${i}.log" 2>&1 & pids+=("$!");done;for p in "${pids[@]}";do wait "$p";done
"$PY" "$PROJECT/systems/b99_balanced1500_eval/build_routes.py" --family "$SHORT" --prompt "$EXP/evaluation/${SHORT}_prompt_b82/records" --trained "$TRACE" --selector "$OUT" --taxonomy "$EXP/taxonomy/eval_predictions.jsonl" --output "$EXP/evaluation/arms"
echo "$SHORT selector PASS"
