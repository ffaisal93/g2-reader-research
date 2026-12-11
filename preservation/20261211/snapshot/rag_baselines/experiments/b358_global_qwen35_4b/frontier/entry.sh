#!/bin/bash
set -euo pipefail
IFS=':' read -r -a batches <<< "$G2_BATCH_LIST"
export SLURM_ARRAY_TASK_ID=${batches[$SLURM_NODEID]}
export RUNTIME=/tmp/g2354_${SLURM_JOB_ID}_${SLURM_LOCALID}
mkdir -p "$RUNTIME"/{hf,xdg,config,tmp,torch,triton,apptainer,inductor}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg XDG_CONFIG_HOME=$RUNTIME/config TMPDIR=$RUNTIME/tmp TORCH_HOME=$RUNTIME/torch TRITON_CACHE_DIR=$RUNTIME/triton APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp TORCHINDUCTOR_CACHE_DIR=$RUNTIME/inductor
if [ "$G2_PHASE" = grade ];then
 bash "$PROJECT/experiments/b358_global_qwen35_4b/frontier/grade_worker.sh"
else
 cp "$PROJECT/experiments/b358_global_qwen35_4b/frontier/server_env.sh" "$RUNTIME/server_env.sh"
 bash "$PROJECT/experiments/b358_global_qwen35_4b/frontier/worker.sh"
fi
