#!/bin/bash
#SBATCH -J policy-fresh-index
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:12:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b328_compiled_source_policy/logs/index-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b328_compiled_source_policy/logs/index-%A_%a.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines
export EXP=$PROJECT/experiments/b328_compiled_source_policy/fresh
export MANIFEST=$EXP/ingestion/confirmation/pdf_manifest.jsonl
export RUNTIME=/tmp/b328_index_$SLURM_JOB_ID
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,apptainer,miopen}
trap 'rm -rf -- "$RUNTIME"' EXIT
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp
export PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TESSDATA_PREFIX=$ROOT/envs/b75_tesseract/share/tessdata
export HOST_PY=$ROOT/multilingual_uncertainty/.venv/bin/python
srun --ntasks=8 --cpus-per-task=7 bash -c '
 set -euo pipefail
 shard=$((SLURM_ARRAY_TASK_ID*8+SLURM_PROCID))
 "$HOST_PY" -B -m systems.b328_compiled_source_policy.fresh extract --shard "$shard"
 "$HOST_PY" "$PROJECT/systems/b102_full_visdombench/render_pages.py" --manifest "$MANIFEST" --asset-root "$EXP/assets" --shard-index "$shard"
'
SYSTEM=$PROJECT/systems/b102_full_visdombench
ENV=$PROJECT/experiments/b102_full_visdombench_2271/env/site-packages
SIF=$ROOT/containers/vllm-rocm7.14.1-v0.23.0.sif
export MIOPEN_USER_DB_PATH=$RUNTIME/miopen/db MIOPEN_CUSTOM_CACHE_DIR=$RUNTIME/miopen/cache
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest apptainer exec --rocm --home "$RUNTIME/home" "$SIF" env PYTHONPATH="$SYSTEM:$ENV:$PROJECT" python "$SYSTEM/embed_node.py" --manifest "$MANIFEST" --asset-root "$EXP/assets" --embedding-root "$EXP/embeddings" --base-model "$ROOT/models/vidore-colqwen2-base" --adapter-model "$ROOT/models/vidore-colqwen2-v0.1-local" --node-index "$SLURM_ARRAY_TASK_ID" --workers 8
