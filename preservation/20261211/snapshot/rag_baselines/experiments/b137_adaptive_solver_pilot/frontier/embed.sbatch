#!/bin/bash
#SBATCH -J adaptive-pilot-features
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b137_adaptive_solver_pilot/logs/embed-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b137_adaptive_solver_pilot/logs/embed-%j.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf;export PROJECT=$ROOT/rag_baselines
EXP=$PROJECT/experiments/b137_adaptive_solver_pilot;PY=$ROOT/multilingual_uncertainty/.venv/bin/python
export RUNTIME=/tmp/b137_embed_$SLURM_JOB_ID
mkdir -p "$RUNTIME"/{home,hf,xdg,triton,tmp,apptainer,build}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TRITON_CACHE_DIR=$RUNTIME/triton TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/build PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1
"$PY" "$PROJECT/systems/b137_adaptive_solver_pilot/features.py"
cp "$ROOT/containers/vllm-rocm7.14.1-v0.23.0.sif" "$RUNTIME/vllm.sif"
apptainer build --sandbox "$RUNTIME/sandbox" "$RUNTIME/vllm.sif"
export APPTAINERENV_PYTHONPATH=$PROJECT APPTAINERENV_HF_HOME=$RUNTIME/hf APPTAINERENV_XDG_CACHE_HOME=$RUNTIME/xdg APPTAINERENV_TRITON_CACHE_DIR=$RUNTIME/triton APPTAINERENV_TMPDIR=$RUNTIME/tmp APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$EXP/frontier/embed_worker.sh"
