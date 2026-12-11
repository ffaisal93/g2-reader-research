#!/bin/bash
#SBATCH -J b102-probe
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:05:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b102_full_visdombench_2271/logs/probe_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b102_full_visdombench_2271/logs/probe_%j.err
set -euo pipefail
SIF=/lustre/orion/lrn088/scratch/faisalf/containers/vllm-rocm7.14.1-v0.23.0.sif
srun --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash -c '
  printf "before rank=%s rocr=%s hip=%s cuda=%s step=%s\n" "$SLURM_PROCID" "${ROCR_VISIBLE_DEVICES:-}" "${HIP_VISIBLE_DEVICES:-}" "${CUDA_VISIBLE_DEVICES:-}" "${SLURM_STEP_GPUS:-}"
  if [[ -n "${ROCR_VISIBLE_DEVICES:-}" ]]; then export HIP_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES"; unset ROCR_VISIBLE_DEVICES; fi
  printf "after rank=%s rocr=%s hip=%s cuda=%s\n" "$SLURM_PROCID" "${ROCR_VISIBLE_DEVICES:-}" "${HIP_VISIBLE_DEVICES:-}" "${CUDA_VISIBLE_DEVICES:-}"
  apptainer exec --rocm "'$SIF'" python -c "import os,torch; print(os.environ.get(\"HIP_VISIBLE_DEVICES\"),os.environ.get(\"ROCR_VISIBLE_DEVICES\"),torch.cuda.device_count()); x=torch.zeros(1024,1024,dtype=torch.bfloat16).to(\"cuda:0\"); print(x.shape,x.dtype,x.device)"
'
