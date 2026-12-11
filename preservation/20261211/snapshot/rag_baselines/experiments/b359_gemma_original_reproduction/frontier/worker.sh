#!/bin/bash
set -euo pipefail
PY=/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python
i=${SLURM_LOCALID:-0}
all_devices=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
export HIP_VISIBLE_DEVICES=$all_devices
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
export RUNTIME=/tmp/match359_${SLURM_JOB_ID}_${i}
mkdir -p "$RUNTIME"/{hf,xdg,config,tmp,torch,triton,apptainer,inductor,kernels,extensions,miopen/db,miopen/cache}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg XDG_CONFIG_HOME=$RUNTIME/config TMPDIR=$RUNTIME/tmp TORCH_HOME=$RUNTIME/torch TRITON_CACHE_DIR=$RUNTIME/triton APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp TORCHINDUCTOR_CACHE_DIR=$RUNTIME/inductor MIOPEN_USER_DB_PATH=$RUNTIME/miopen/db MIOPEN_CUSTOM_CACHE_DIR=$RUNTIME/miopen/cache PYTORCH_KERNEL_CACHE_PATH=$RUNTIME/kernels TORCH_EXTENSIONS_DIR=$RUNTIME/extensions
args=(--batch "$MATCH_BATCH" --batches "$MATCH_BATCHES" --worker "$SLURM_PROCID" --workers "$MATCH_WORKERS")
case "$MATCH_PHASE" in
 teacher|grade) bash "$PROJECT/experiments/b359_gemma_original_reproduction/frontier/teacher_worker.sh";;
 train) "$PY" -u -B -m systems.b359_gemma_original_reproduction.train --family "$MATCH_FAMILY" --model "$MODEL_PATH";;
 generation_smoke|critic_generate|policy_generate|features)
  "$PY" -u -B -m systems.b359_gemma_original_reproduction.entry "$MATCH_PHASE" "${args[@]}";;
 *)
  IFS=',' read -r -a devices <<< "$all_devices"
  critic_devices=$(IFS=',';echo "${devices[*]:0:SUITE_TP}")
  generator_devices=$(IFS=',';echo "${devices[*]:SUITE_TP:SUITE_TP}")
  source "$PROJECT/experiments/b359_gemma_original_reproduction/frontier/server_env.sh"
  start_server
  trap stop_server EXIT
  export HIP_VISIBLE_DEVICES=$critic_devices
  "$PY" -u -B -m systems.b359_gemma_original_reproduction.entry "$MATCH_PHASE" "${args[@]}" --endpoint "$endpoint";;
esac
