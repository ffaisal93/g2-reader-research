#!/bin/bash
#SBATCH -J b355-joint-five
#SBATCH -p extended
#SBATCH -A lrn088
#SBATCH -N 20
#SBATCH --ntasks=20
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 01:00:00
#SBATCH --time-min=00:30:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b355_joint_draft_baseline/logs/full-%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b355_joint_draft_baseline/logs/full-%j.err
set -euo pipefail
export PROJECT=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
export SCOPE_CONTAINER=/lustre/orion/lrn088/scratch/faisalf/containers/scope_vllm_rocm_readonly_rootfs
export PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
cd "$PROJECT"
/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -u -B -m systems.b355_joint_draft_baseline.run pool
