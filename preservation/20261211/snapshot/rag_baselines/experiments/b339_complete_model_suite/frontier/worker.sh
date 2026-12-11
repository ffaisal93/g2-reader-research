#!/bin/bash
set -euo pipefail
PY=/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python
EXP=$PROJECT/experiments/b339_complete_model_suite
i=${SLURM_LOCALID:-0}
all_devices=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
export HIP_VISIBLE_DEVICES=$all_devices
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
native_cache=/tmp/suite339_${SLURM_JOB_ID}_${i}/native
export TMPDIR=$native_cache/tmp TORCHINDUCTOR_CACHE_DIR=$native_cache/inductor
export MIOPEN_USER_DB_PATH=$native_cache/miopen/db MIOPEN_CUSTOM_CACHE_DIR=$native_cache/miopen/cache TRITON_CACHE_DIR=$native_cache/triton PYTORCH_KERNEL_CACHE_PATH=$native_cache/kernels TORCH_EXTENSIONS_DIR=$native_cache/extensions XDG_CONFIG_HOME=$native_cache/config
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$TRITON_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$XDG_CONFIG_HOME"
case "$SUITE_PHASE" in
 embed) exec "$PY" -B -m systems.b339_complete_model_suite.run embed --worker "$i";;
 train) exec "$PY" -u -B -m systems.b339_complete_model_suite.train --family "$SUITE_FAMILY" --model "$MODEL_PATH";;
 features) exec "$PY" -u -B -m systems.b339_complete_model_suite.features --family "$SUITE_FAMILY" --batch "$SUITE_BATCH" --batches "$SUITE_BATCHES" --worker "$i" --workers "$SUITE_WORKERS";;
 development_teacher|evaluation_teacher) exec bash "$EXP/frontier/teacher_worker.sh";;
esac
IFS=',' read -r -a devices <<< "$all_devices"
if [[ "$SUITE_PHASE" = full || "$SUITE_PHASE" = full_smoke ]]; then
 critic_devices=$(IFS=','; echo "${devices[*]:0:SUITE_TP}")
 generator_devices=$(IFS=','; echo "${devices[*]:SUITE_TP:SUITE_TP}")
else
 critic_devices=${devices[0]}
 generator_devices=$all_devices
fi
source "$EXP/frontier/server_env.sh"
start_server
trap 'stop_server' EXIT
export HIP_VISIBLE_DEVICES=$critic_devices
case "$SUITE_PHASE" in
 dev|dev_smoke) phase=dev;;
 full|full_smoke|fixed|fixed_smoke) phase=full;;
esac
extra=()
if [[ "$SUITE_PHASE" = fixed* ]]; then extra+=(--fixed);fi
if [[ "$SUITE_PHASE" = *_smoke ]]; then extra+=(--smoke);fi
"$PY" -u -B -m systems.b339_complete_model_suite.run "$phase" --family "$SUITE_FAMILY" --batch "$SUITE_BATCH" --batches "$SUITE_BATCHES" --worker "$i" --workers "$SUITE_WORKERS" --endpoint "$endpoint" "${extra[@]}"
