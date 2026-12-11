#!/bin/bash
set -euo pipefail
export HIP_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}
unset ROCR_VISIBLE_DEVICES
export SLURM_ARRAY_JOB_ID=$SLURM_JOB_ID SLURM_ARRAY_TASK_ID=$SLURM_PROCID
export RUNTIME=/tmp/b355g_${SLURM_JOB_ID}_${SLURM_PROCID}
mkdir -p "$RUNTIME"/{hf,xdg,config,tmp,torch,triton,apptainer,inductor}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg XDG_CONFIG_HOME=$RUNTIME/config TMPDIR=$RUNTIME/tmp TORCH_HOME=$RUNTIME/torch TRITON_CACHE_DIR=$RUNTIME/triton APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp
export TORCHINDUCTOR_CACHE_DIR=$RUNTIME/inductor
bash "$PROJECT/experiments/b355_joint_draft_baseline/frontier/teacher_worker.sh"
