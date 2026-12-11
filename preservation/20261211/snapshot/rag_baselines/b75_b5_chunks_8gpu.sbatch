#!/bin/bash
#SBATCH -J b75_b5chunks
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --chdir=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
#SBATCH -t 00:30:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/b75_b5_text_records_v1/logs/chunks_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/b75_b5_text_records_v1/logs/chunks_%j.err

set -euo pipefail

TASK_ROOT=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$TASK_ROOT/rag_baselines
OUTPUT_ROOT=$PROJECT/b75_b5_text_records_v1
SHARD_ID=${TEXT_SHARD_ID:?Submit with TEXT_SHARD_ID set to 0, 1, 2, or 3}
RUNTIME=$TASK_ROOT/runtime/b75_text/$SLURM_JOB_ID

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

case "$SHARD_ID" in
  0)
    SHARD_NAME=fetaqa_scigraphqa
    DATASETS=(fetaqa scigraphqa)
    ;;
  1)
    SHARD_NAME=qasper
    DATASETS=(qasper)
    ;;
  2)
    SHARD_NAME=slidevqa
    DATASETS=(slidevqa)
    ;;
  3)
    SHARD_NAME=spiqa
    DATASETS=(spiqa)
    ;;
  *)
    echo "Invalid TEXT_SHARD_ID=$SHARD_ID" >&2
    exit 2
    ;;
esac

OUTPUT=$OUTPUT_ROOT/shards/$SHARD_NAME
mkdir -p "$OUTPUT"
echo "job_id=$SLURM_JOB_ID shard=$SHARD_ID name=$SHARD_NAME datasets=${DATASETS[*]} host=$(hostname -f)"
echo "gpu_ids=${SLURM_JOB_GPUS:-unknown} home=$HOME output=$OUTPUT"
tesseract --version | head -4

srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest \
  /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python \
  "$PROJECT/systems/b75_dual_evidence_teacher/build_b5_text_records.py" \
    --manifest "$PROJECT/sft_1000_v2/manifest.jsonl" \
    --output "$OUTPUT" \
    --model "$TASK_ROOT/models/bge-base-en-v1.5" \
    --device cuda \
    --gpu-count 8 \
    --batch-size 128 \
    --top-k 7 \
    --scope dataset \
    --chunk-size 3000 \
    --chunk-overlap 300 \
    --ocr-workers 32 \
    --datasets "${DATASETS[@]}" \
    --old-prefix /mnt/maxtox-nfs-student/zff/generate_data/evidence_family_training/data/sft_1000_v2 \
    --new-prefix "$PROJECT/sft_1000_v2" \
    --tesseract-command "$TASK_ROOT/envs/b75_tesseract/bin/tesseract" \
    --tessdata "$TESSDATA_PREFIX"

echo "chunk shard $SHARD_ID finished"
