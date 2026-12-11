#!/bin/bash
#SBATCH -J b358-g2-q354-gpu
#SBATCH -p extended
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 02:00:00
#SBATCH --time-min=00:20:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b358_global_qwen35_4b/logs/run-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b358_global_qwen35_4b/logs/run-%A_%a.err
set -euo pipefail
export PROJECT=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
export SCOPE_CONTAINER=/lustre/orion/lrn088/scratch/faisalf/containers/scope_vllm_rocm_readonly_rootfs
export TIKTOKEN_CACHE_DIR=$PROJECT/experiments/b337_g2_qwen3vl32b/tiktoken_cache
export FAMILY_INDEX=1 MODEL_PATH=/lustre/orion/lrn088/scratch/faisalf/models/Qwen-Qwen3.5-4B
export PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
cd "$PROJECT"
if [ "$G2_PHASE" = grade ];then
 srun --kill-on-bad-exit=1 --ntasks="$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash "$PROJECT/experiments/b358_global_qwen35_4b/frontier/entry.sh"
else
 srun --kill-on-bad-exit=1 --ntasks=$((SLURM_JOB_NUM_NODES*8)) --ntasks-per-node=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$PROJECT/experiments/b358_global_qwen35_4b/frontier/entry.sh"
fi
