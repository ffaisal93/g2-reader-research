#!/bin/bash
#SBATCH -J b100-merge
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:10:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b100_q35_base_b82_selector/logs/merge_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b100_q35_base_b82_selector/logs/merge_%j.err
set -euo pipefail
S=/lustre/orion/lrn088/scratch/faisalf
P=$S/rag_baselines
E=$P/experiments/b100_q35_base_b82_selector
PY=$S/multilingual_uncertainty/.venv/bin/python
MODEL=$S/models/Qwen-Qwen3.5-2B
OUT=$E/selector/adapter
MERGED=$E/selector/merged
R=/tmp/b100_merge_${SLURM_JOB_ID}
rm -rf "$MERGED"
mkdir -p "$R"/{home,hf,xdg,tmp}
export HOME=$R/home HF_HOME=$R/hf XDG_CACHE_HOME=$R/xdg TMPDIR=$R/tmp PYTHONPATH=$P
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest \
  "$PY" "$P/training_packets/qwen35_b40_b47_replication_20261022/scripts/merge_lora.py" \
  --base "$MODEL" --adapter "$OUT" --output "$MERGED" --dtype float16
test -s "$MERGED/model.safetensors"
echo "selector merge PASS"
