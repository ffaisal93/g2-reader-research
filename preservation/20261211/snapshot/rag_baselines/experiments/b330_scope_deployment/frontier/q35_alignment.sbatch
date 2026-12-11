#!/bin/bash
#SBATCH -J scope-q35-alignment
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:20:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b330_scope_deployment/logs/q35-alignment-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b330_scope_deployment/logs/q35-alignment-%j.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines RUNTIME=$ROOT/rag_baselines/experiments/b330_scope_deployment/runtime/q35_alignment_$SLURM_JOB_ID
export SCOPE_CONTAINER=$ROOT/containers/scope_vllm_rocm_readonly_rootfs
mkdir -p "$RUNTIME"/{hf,xdg,config,tmp,torch,triton,apptainer}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg XDG_CONFIG_HOME=$RUNTIME/config TMPDIR=$RUNTIME/tmp TORCH_HOME=$RUNTIME/torch TRITON_CACHE_DIR=$RUNTIME/triton APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PROJECT HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
cp "$PROJECT/experiments/b330_scope_deployment/frontier/server_env.sh" "$RUNTIME/server_env.sh"
cp "$PROJECT/experiments/b330_scope_deployment/frontier/q35_alignment_worker.sh" "$RUNTIME/worker.sh"
cd "$PROJECT"
srun --kill-on-bad-exit=0 --ntasks=4 --gpus-per-task=2 --cpus-per-task=14 --gpu-bind=closest bash "$RUNTIME/worker.sh"

/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -B -m systems.b330_scope_deployment.audit merge_q35
