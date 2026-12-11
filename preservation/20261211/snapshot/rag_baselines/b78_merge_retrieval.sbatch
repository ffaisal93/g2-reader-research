#!/bin/bash
#SBATCH -J b78_merge
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --chdir=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
#SBATCH -t 00:10:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/b78_b5_text_records_v1/logs/merge_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/b78_b5_text_records_v1/logs/merge_%j.err

set -euo pipefail
TASK_ROOT=/lustre/orion/lrn088/scratch/faisalf
export HOME=$TASK_ROOT/runtime/b78_merge/$SLURM_JOB_ID/home
export XDG_CACHE_HOME=$TASK_ROOT/runtime/b78_merge/$SLURM_JOB_ID/xdg
export TMPDIR=$TASK_ROOT/runtime/b78_merge/$SLURM_JOB_ID/tmp
export TMP=$TMPDIR TEMP=$TMPDIR
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$TMPDIR"
srun $TASK_ROOT/multilingual_uncertainty/.venv/bin/python \
  $TASK_ROOT/rag_baselines/systems/b78_text_grounding/merge_pdf_text_shards.py
