#!/bin/bash
#SBATCH -J q35-b82
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-4%5
#SBATCH -t 00:35:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b83_qwen35_2b_live_router/logs/train-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b83_qwen35_2b_live_router/logs/train-%A_%a.err

set -euo pipefail
: "${BANK:?set BANK=lr1e5 or lr5e5}"
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
EXP=$PROJECT/experiments/b83_qwen35_2b_live_router
SOURCE=$PROJECT/training_packets/qwen35_b40_b47_optimized_20261022
REPLICATION=$PROJECT/training_packets/qwen35_b40_b47_replication_20261022
BASE=$SOURCE/outputs/delta16_base/b47/raw_merged
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python
TASKS=(search locate ask ground solve)
TASK=${TASKS[$SLURM_ARRAY_TASK_ID]}
case "$BANK" in
  lr1e5) LR=1e-5 ;;
  lr5e5) LR=5e-5 ;;
  *) echo "unknown bank $BANK" >&2; exit 2 ;;
esac
if [[ "$TASK" == ground ]]; then RECORDS=600; EPOCHS=1; else RECORDS=300; EPOCHS=2; fi
UPDATES=75
OUT=$EXP/adapters/$BANK/$TASK
MERGED=$EXP/merged_models/$BANK/$TASK
RUNTIME=/tmp/q35_b82_${BANK}_${TASK}_${SLURM_JOB_ID}
if [[ "${SKIP_TRAIN:-0}" != 1 ]]; then rm -rf "$OUT"; fi
rm -rf "$MERGED"
mkdir -p "$OUT" "$(dirname "$MERGED")" "$EXP/logs" "$RUNTIME"/{home,hf,xdg,tmp,triton,torch}
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp
export TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$PROJECT QWEN_VL_TRAIN_MAX_PIXELS=501760
ARGS=(
  --train "$EXP/data/${TASK}_train.jsonl" --output "$OUT" --packet-root / --model "$BASE"
  --epochs "$EPOCHS" --max-updates "$UPDATES" --learning-rate "$LR" --gradient-accumulation 1
  --warmup-ratio 0.05 --seed 20261023 --save-every "$UPDATES" --mixed-precision bf16
  --target-profile delta_all --lora-rank 16 --lora-alpha 32 --lora-dropout 0.05 --weight-decay 0.01
)
printf '%q\n' "${ARGS[@]}" > "$RUNTIME/args.txt"
export PY EXP RUNTIME
if [[ "${SKIP_TRAIN:-0}" != 1 ]]; then srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash -c '
  set -euo pipefail
  export HOME="$RUNTIME/home" HF_HOME="$RUNTIME/hf" XDG_CACHE_HOME="$RUNTIME/xdg" TMPDIR="$RUNTIME/tmp"
  export TRITON_CACHE_DIR="$RUNTIME/triton" TORCH_HOME="$RUNTIME/torch" PYTHONPATH="$EXP/../.."
  export QWEN_VL_TRAIN_MAX_PIXELS=501760
  mapfile -t quoted < "$RUNTIME/args.txt"
  args=(); for item in "${quoted[@]}"; do eval "args+=( $item )"; done
  "$PY" -m accelerate.commands.launch --multi_gpu --num_processes 8 --mixed_precision bf16 --dynamo_backend no \
    "$EXP/scripts/train_qwen35_specialist.py" "${args[@]}"
' > "$OUT/training.log" 2>&1; fi
test -s "$OUT/final/adapter_model.safetensors"
"$PY" - "$OUT/training_state.json" "$RECORDS" "$UPDATES" <<'PY'
import json,sys
x=json.load(open(sys.argv[1])); records=int(sys.argv[2]); updates=int(sys.argv[3])
assert x['records']==records and x['actual_optimizer_updates']==x['updates']==updates, x
assert x['effective_global_batch']==8 and x['target_profile']=='delta_all', x
PY
"$PY" "$REPLICATION/scripts/merge_lora.py" --base "$BASE" --adapter "$OUT/final" --output "$MERGED" --dtype float16 \
  > "$OUT/merge.log" 2>&1
test -s "$MERGED/model.safetensors"
cat > "$OUT/TASK_MANIFEST.json" <<EOF
{"status":"PASS","bank":"$BANK","task":"$TASK","base":"$BASE","records":$RECORDS,"updates":$UPDATES,"learning_rate":$LR,"job_id":"$SLURM_JOB_ID","array_task_id":$SLURM_ARRAY_TASK_ID}
EOF
echo "$BANK $TASK PASS"
