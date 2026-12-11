#!/bin/bash
#SBATCH -J b104-bm25
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --array=0-4%5
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b104_visdom_reader_2271/logs/bm25_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b104_visdom_reader_2271/logs/bm25_%A_%a.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b104_visdom_reader_2271
PY=$ROOT/multilingual_uncertainty/.venv/bin/python
DATASETS=(paper_tab feta_tab scigraphqa spiqa slidevqa)
DATASET=${DATASETS[$SLURM_ARRAY_TASK_ID]}
RUNTIME=/tmp/b104_bm25_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
mkdir -p "$RUNTIME" "$EXP/logs" "$EXP/retrieval/$DATASET"
export HOME=$RUNTIME PYTHONPATH=$ROOT/envs/b75_text_pkgs:$PROJECT
export LD_LIBRARY_PATH=$ROOT/envs/b75_tesseract/lib:${LD_LIBRARY_PATH:-}
"$PY" "$PROJECT/systems/b104_visdom_reader/build_bm25.py" \
  --dataset "$DATASET" --official "$PROJECT/benchmarks/VisDoM_official" \
  --diagnostic "$EXP/data/full2271_diagnostic.jsonl" --output "$EXP/retrieval/$DATASET" \
  --tesseract "$ROOT/envs/b75_tesseract/bin/tesseract" \
  --tessdata "$ROOT/envs/b75_tesseract/share/tessdata" --workers 12
