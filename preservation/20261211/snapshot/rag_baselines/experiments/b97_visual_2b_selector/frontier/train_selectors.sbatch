#!/bin/bash
#SBATCH -J b97-visual
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-1%2
#SBATCH -t 01:00:00
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b97_visual_2b_selector/logs/train_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b97_visual_2b_selector/logs/train_%A_%a.err

set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
EXP=$PROJECT/experiments/b97_visual_2b_selector
SYSTEM=$PROJECT/systems/b94_2b_candidate_selector
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python
FAMILIES=(qwen3 qwen35)
FAMILY=${FAMILIES[$SLURM_ARRAY_TASK_ID]}
if [[ "$FAMILY" == qwen3 ]]; then
  MODEL=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/models_deploy/b47
else
  MODEL=$PROJECT/training_packets/qwen35_b40_b47_optimized_20261022/outputs/delta16_base/b47/raw_merged
fi
OUT=$EXP/adapters/$FAMILY
MERGED=$EXP/merged/$FAMILY
RUNTIME=/tmp/b96_${FAMILY}_${SLURM_JOB_ID}
if [[ "${SKIP_TRAIN:-0}" != 1 ]]; then rm -rf "$OUT"; fi
rm -rf "$MERGED"
mkdir -p "$OUT" "$(dirname "$MERGED")" "$EXP/logs" "$RUNTIME"/{home,hf,xdg,tmp,triton,torch}
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp
export TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch PYTHONPATH=$PROJECT
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=6
export PY SYSTEM FAMILY MODEL EXP OUT MERGED

if [[ "${SKIP_TRAIN:-0}" != 1 ]]; then srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash -c '
  set -euo pipefail
  if [ -n "${ROCR_VISIBLE_DEVICES:-}" ]; then export HIP_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES"; unset ROCR_VISIBLE_DEVICES; fi
  "$PY" -m accelerate.commands.launch --multi_gpu --num_processes 8 --mixed_precision bf16 --dynamo_backend no \
    "$SYSTEM/train_selector.py" --family "$FAMILY" --model "$MODEL" \
    --train "$EXP/data/$FAMILY/train.jsonl" --output "$OUT" \
    --epochs 1 --learning-rate 4e-5 --warmup-ratio 0.05 --cutoff 2048 --seed 94017 --rank 16 --visual --max-pixels 250880
' > "$OUT/training.log" 2>&1; fi
test -s "$OUT/adapter_model.safetensors"
test -s "$OUT/TRAINING_COMPLETE.json"
"$PY" "$PROJECT/training_packets/qwen35_b40_b47_replication_20261022/scripts/merge_lora.py" \
  --base "$MODEL" --adapter "$OUT" --output "$MERGED" --dtype float16 > "$OUT/merge.log" 2>&1
test -s "$MERGED/model.safetensors"
echo "$FAMILY selector PASS"
