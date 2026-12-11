#!/bin/bash
#SBATCH -J fresh-native-retrieve
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:12:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b318_fresh_adaptive_confirmation/logs/native-retrieve-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b318_fresh_adaptive_confirmation/logs/native-retrieve-%j.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b318_fresh_adaptive_confirmation
SPLIT=${SPLIT:-confirmation}
RUNTIME=/tmp/b318_retrieve_$SLURM_JOB_ID
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,apptainer,miopen}
trap 'rm -rf -- "$RUNTIME"' EXIT
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp
export PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MIOPEN_USER_DB_PATH=$RUNTIME/miopen/db MIOPEN_CUSTOM_CACHE_DIR=$RUNTIME/miopen/cache
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
ENV=$PROJECT/experiments/b102_full_visdombench_2271/env/site-packages
SIF=$ROOT/containers/vllm-rocm7.14.1-v0.23.0.sif
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest apptainer exec --rocm --home "$RUNTIME/home" "$SIF" env PYTHONPATH="$ENV:$PROJECT" python -m systems.b318_fresh_adaptive_confirmation.retrieve --split "$SPLIT" --base "$ROOT/models/vidore-colqwen2-base" --adapter "$ROOT/models/vidore-colqwen2-v0.1-local"
"$ROOT/multilingual_uncertainty/.venv/bin/python" -m systems.b318_fresh_adaptive_confirmation.native finalize --split "$SPLIT"
