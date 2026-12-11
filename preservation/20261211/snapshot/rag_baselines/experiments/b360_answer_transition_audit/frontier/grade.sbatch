#!/bin/bash
#SBATCH -J b360-transition-labels
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:30:00
#SBATCH --time-min=00:10:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b360_answer_transition_audit/logs/job-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b360_answer_transition_audit/logs/job-%A_%a.err
set -euo pipefail
export PROJECT=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
export SCOPE_CONTAINER=/lustre/orion/lrn088/scratch/faisalf/containers/scope_vllm_rocm_readonly_rootfs
export RUNTIME=$PROJECT/experiments/b360_answer_transition_audit/runtime/$SLURM_JOB_ID
mkdir -p "$RUNTIME"/{hf,xdg,config,tmp,torch,triton,apptainer}
export TORCHINDUCTOR_CACHE_DIR=$RUNTIME/inductor
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg XDG_CONFIG_HOME=$RUNTIME/config TMPDIR=$RUNTIME/tmp TORCH_HOME=$RUNTIME/torch TRITON_CACHE_DIR=$RUNTIME/triton APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PROJECT HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
cd "$PROJECT"
exec srun --kill-on-bad-exit=1 --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash "$PROJECT/experiments/b360_answer_transition_audit/frontier/teacher_worker.sh"
