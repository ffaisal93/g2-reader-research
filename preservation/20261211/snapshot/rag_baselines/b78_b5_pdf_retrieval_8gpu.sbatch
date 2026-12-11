#!/bin/bash
#SBATCH -J b78_pdf_b5
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --chdir=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
#SBATCH -t 00:30:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/b78_b5_text_records_v1/logs/retrieval_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/b78_b5_text_records_v1/logs/retrieval_%A_%a.err
#SBATCH --array=0-2

set -euo pipefail
TASK_ROOT=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$TASK_ROOT/rag_baselines
SOURCE=$PROJECT/b78_text_grounding_sources_500
OUTPUT_ROOT=$PROJECT/b78_b5_text_records_v1
RUNTIME=$TASK_ROOT/runtime/b78_text/$SLURM_JOB_ID

export HOME=$RUNTIME/home
export HF_HOME=$TASK_ROOT/huggingface
export HF_HUB_CACHE=$HF_HOME/hub
export XDG_CACHE_HOME=$RUNTIME/xdg
export TORCH_HOME=$RUNTIME/torch
export TRANSFORMERS_CACHE=$RUNTIME/transformers
export PIP_CACHE_DIR=$TASK_ROOT/cache/pip
export TMPDIR=$RUNTIME/tmp
export TEMP=$TMPDIR
export TMP=$TMPDIR
export PYTHONPATH=$TASK_ROOT/envs/b75_text_pkgs:${PYTHONPATH:-}
export PATH=$TASK_ROOT/envs/b75_tesseract/bin:$PATH
export TESSDATA_PREFIX=$TASK_ROOT/envs/b75_tesseract/share/tessdata
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "$HOME" "$HF_HUB_CACHE" "$XDG_CACHE_HOME" "$TORCH_HOME" \
  "$TRANSFORMERS_CACHE" "$PIP_CACHE_DIR" "$TMPDIR" "$OUTPUT_ROOT/logs"

case "$SLURM_ARRAY_TASK_ID" in
  0) DATASET=qasper ;;
  1) DATASET=scigraphqa ;;
  2) DATASET=spiqa ;;
  *) exit 2 ;;
esac
OUTPUT=$OUTPUT_ROOT/shards/$DATASET
mkdir -p "$OUTPUT"
echo "job=$SLURM_JOB_ID dataset=$DATASET host=$(hostname -f) gpus=${SLURM_JOB_GPUS:-unknown}"

srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest \
  $TASK_ROOT/multilingual_uncertainty/.venv/bin/python \
  "$PROJECT/systems/b78_text_grounding/build_pdf_text_records.py" \
    --manifest "$SOURCE/PDF_QUESTION_VISUAL_EVIDENCE.jsonl" \
    --output "$OUTPUT" \
    --dataset "$DATASET" \
    --model "$TASK_ROOT/models/bge-base-en-v1.5" \
    --device cuda --gpu-count 8 --batch-size 128 \
    --top-k 7 --chunk-size 3000 --chunk-overlap 300 \
    --workers 24 \
    --tesseract "$TASK_ROOT/envs/b75_tesseract/bin/tesseract"

echo "finished dataset=$DATASET"
