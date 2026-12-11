#!/bin/bash
#SBATCH -J shared-prefix-parallel-smoke
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b139_shared_prefix_controller/logs/parallel-smoke-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b139_shared_prefix_controller/logs/parallel-smoke-%j.err
set -euo pipefail
export PROJECT=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
export RUNTIME=/tmp/b139_parallel_$SLURM_JOB_ID
mkdir -p "$RUNTIME"/{hf,xdg,tmp,triton,torch,miopen}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4
export MIOPEN_USER_DB_PATH=$RUNTIME/miopen/db MIOPEN_CUSTOM_CACHE_DIR=$RUNTIME/miopen/cache MIOPEN_FIND_MODE=FAST MIOPEN_FIND_ENFORCE=NONE
PY=/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python
for spec in 'q3 0,1' 'q35 2,3' 'gemma4_e4b 4,5';do
 read -r family gpus <<< "$spec"
 "$PY" -m systems.b139_shared_prefix_controller.parallel --family "$family" --gpus "$gpus" --smoke &
done
wait
