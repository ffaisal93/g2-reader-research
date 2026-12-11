#!/bin/bash
#SBATCH -J b354-gemma-three
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:45:00
#SBATCH --time-min=00:20:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b354_gemma_original_plus_visual/logs/%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b354_gemma_original_plus_visual/logs/%A_%a.err
set -euo pipefail
export PROJECT=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
export SCOPE_CONTAINER=/lustre/orion/lrn088/scratch/faisalf/containers/scope_vllm_rocm_readonly_rootfs
export MODEL_PATH=/lustre/orion/lrn088/scratch/faisalf/models/google-gemma-4-E4B-it
export RUNTIME=$PROJECT/experiments/b354_gemma_original_plus_visual/runtime/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
mkdir -p "$RUNTIME"/{hf,xdg,config,tmp,torch,triton,apptainer}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg XDG_CONFIG_HOME=$RUNTIME/config TMPDIR=$RUNTIME/tmp TORCH_HOME=$RUNTIME/torch TRITON_CACHE_DIR=$RUNTIME/triton APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PROJECT HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
cd "$PROJECT"
if [ "$PHASE" = train ];then
 export MASTER_ADDR=$(hostname) MASTER_PORT=$((51000+SLURM_JOB_ID%10000))
fi
case "$PHASE" in
 generate|train|features) workers=8;gpus=1;cpus=7;;
 teacher|grade) workers=1;gpus=8;cpus=56;;
 *) workers=4;gpus=2;cpus=14;;
esac
total_workers=$((workers*SLURM_JOB_NUM_NODES))
srun --kill-on-bad-exit=1 --ntasks="$total_workers" --ntasks-per-node="$workers" --gpus-per-task="$gpus" --cpus-per-task="$cpus" --gpu-bind=closest bash "$PROJECT/experiments/b354_gemma_original_plus_visual/frontier/worker.sh"
