#!/bin/bash
#SBATCH -J b101-train
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:30:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b101_q3_b47_b82_selector/logs/train_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b101_q3_b47_b82_selector/logs/train_%j.err
set -euo pipefail
S=/lustre/orion/lrn088/scratch/faisalf; P=$S/rag_baselines; E=$P/experiments/b101_q3_b47_b82_selector
PY=$S/multilingual_uncertainty/.venv/bin/python; MODEL=$S/models/Qwen-Qwen3-VL-2B-Instruct
OUT=$E/selector/adapter; MERGED=$E/selector/merged; R=/tmp/b101_train_${SLURM_JOB_ID}
rm -rf "$OUT" "$MERGED"; mkdir -p "$OUT" "$R"/{home,hf,xdg,tmp,triton,torch}
export HOME=$R/home HF_HOME=$R/hf XDG_CACHE_HOME=$R/xdg TMPDIR=$R/tmp TRITON_CACHE_DIR=$R/triton TORCH_HOME=$R/torch
export PYTHONPATH=$P TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=6
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash -c '
if [ -n "${ROCR_VISIBLE_DEVICES:-}" ]; then export HIP_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES"; unset ROCR_VISIBLE_DEVICES; fi
/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -m accelerate.commands.launch \
 --multi_gpu --num_processes 8 --mixed_precision bf16 --dynamo_backend no \
 /lustre/orion/lrn088/scratch/faisalf/rag_baselines/systems/b94_2b_candidate_selector/train_selector.py \
 --family qwen3 --model /lustre/orion/lrn088/scratch/faisalf/models/Qwen-Qwen3-VL-2B-Instruct \
 --train /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b101_q3_b47_b82_selector/selector/data/train.jsonl \
 --output /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b101_q3_b47_b82_selector/selector/adapter \
 --epochs 1 --learning-rate 4e-5 --warmup-ratio .05 --cutoff 2048 --seed 10103 --rank 16' > "$OUT/training.log" 2>&1
"$PY" "$P/training_packets/qwen35_b40_b47_replication_20261022/scripts/merge_lora.py" \
  --base "$MODEL" --adapter "$OUT" --output "$MERGED" --dtype float16 > "$OUT/merge.log" 2>&1
test -s "$MERGED/model.safetensors"
