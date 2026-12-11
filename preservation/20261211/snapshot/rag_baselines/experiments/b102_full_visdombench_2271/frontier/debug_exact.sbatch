#!/bin/bash
#SBATCH -J b102-exact
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:05:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b102_full_visdombench_2271/logs/exact_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b102_full_visdombench_2271/logs/exact_%j.err
set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
EXP=$PROJECT/experiments/b102_full_visdombench_2271
SYSTEM=$PROJECT/systems/b102_full_visdombench
SIF=$SCRATCH/containers/vllm-rocm7.14.1-v0.23.0.sif
IMAGE=$PROJECT/sft_1000_v2/assets/qasper/qasper__60fd7ef7986a5752b31d3bd12bbc7da6843547a4_0.jpg
RUNTIME=/tmp/b102_exact_${SLURM_JOB_ID}
mkdir -p "$RUNTIME"
srun --ntasks=1 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash -c '
set -euo pipefail
if [[ -n "${ROCR_VISIBLE_DEVICES:-}" ]]; then export HIP_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES"; unset ROCR_VISIBLE_DEVICES; fi
apptainer exec --rocm "'$SIF'" env PYTHONPATH="'$EXP'/env/site-packages:'$SYSTEM'" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 B102_GPU_TRANSFER_LOCK="'$RUNTIME'/gpu_transfer.lock" python "'$SYSTEM'/debug_exact.py" --model "'$SCRATCH'/models/vidore-colqwen2-v0.1-local" --image "'$IMAGE'"
'
