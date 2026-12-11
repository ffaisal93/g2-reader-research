#!/bin/bash
#SBATCH -J b102-index
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-14%15
#SBATCH -t 00:30:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b102_full_visdombench_2271/logs/index_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b102_full_visdombench_2271/logs/index_%A_%a.err

set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
EXP=$PROJECT/experiments/b102_full_visdombench_2271
SYSTEM=$PROJECT/systems/b102_full_visdombench
SIF=$SCRATCH/containers/vllm-rocm7.14.1-v0.23.0.sif
BASE=$SCRATCH/models/vidore-colqwen2-base
ADAPTER=$SCRATCH/models/vidore-colqwen2-v0.1-local
ENV=$EXP/env/site-packages
HOST_PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python
RUNTIME=/tmp/b102_index_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,apptainer} "$EXP"/{logs,data/assets/ingested,data/embeddings}
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp
export APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

srun --ntasks=8 --cpus-per-task=7 bash -c '
  set -euo pipefail
  GLOBAL_SHARD=$((SLURM_ARRAY_TASK_ID*8+SLURM_PROCID))
  # Poppler is installed on the Frontier host but not in the vLLM image. Render
  # before creating any ROCm context; render_and_embed then reuses these pages.
  "'$HOST_PY'" "'$SYSTEM'/render_pages.py" \
    --manifest "'$EXP'/data/pdf_manifest.jsonl" \
    --asset-root "'$EXP'/data/assets/ingested" \
    --shard-index "$GLOBAL_SHARD"
'

srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest \
  apptainer exec --rocm "$SIF" env \
    HOME="$RUNTIME/home" HF_HOME="$RUNTIME/hf" XDG_CACHE_HOME="$RUNTIME/xdg" \
    TMPDIR="$RUNTIME/tmp" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PYTHONPATH="$SYSTEM:$ENV:$PROJECT" \
    python "$SYSTEM/embed_node.py" \
      --manifest "$EXP/data/pdf_manifest.jsonl" \
      --asset-root "$EXP/data/assets/ingested" \
      --embedding-root "$EXP/data/embeddings" \
      --base-model "$BASE" --adapter-model "$ADAPTER" \
      --node-index "$SLURM_ARRAY_TASK_ID" --workers 8 --max-pages "${MAX_PAGES:-0}"

echo "stage1 array task $SLURM_ARRAY_TASK_ID PASS"
