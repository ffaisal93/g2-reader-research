#!/bin/bash
set -euo pipefail
PY=/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python
EXP=$PROJECT/experiments/b354_gemma_original_plus_visual
i=${SLURM_LOCALID:-0}
all_devices=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
export HIP_VISIBLE_DEVICES=$all_devices
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
cache=/tmp/original354_${SLURM_JOB_ID}_${i}
export TMPDIR=$cache/tmp TORCHINDUCTOR_CACHE_DIR=$cache/inductor TRITON_CACHE_DIR=$cache/triton XDG_CONFIG_HOME=$cache/config MIOPEN_USER_DB_PATH=$cache/miopen/db MIOPEN_CUSTOM_CACHE_DIR=$cache/miopen/cache
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$XDG_CONFIG_HOME" "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
if [ "$PHASE" = grade ] || [ "$PHASE" = teacher ];then
 export SLURM_ARRAY_TASK_ID=${SLURM_PROCID:-0}
 bash "$EXP/frontier/teacher_worker.sh"
elif [ "$PHASE" = train ];then
 "$PY" -u -B -m systems.b354_gemma_original_plus_visual.train --family gemma4_e4b --model "$MODEL_PATH"
elif [ "$PHASE" = generate ] || [ "$PHASE" = features ];then
 "$PY" -u -B -m systems.b354_gemma_original_plus_visual.run "$PHASE" --worker "$i"
else
 IFS=',' read -r -a devices <<< "$all_devices"
 critic_devices=${devices[0]}
 generator_devices=${devices[1]}
 export FAMILY_INDEX=2 SUITE_TP=1
 source "$EXP/frontier/server_env.sh"
 start_server
 trap stop_server EXIT
 export HIP_VISIBLE_DEVICES=$critic_devices
 "$PY" -u -B -m systems.b354_gemma_original_plus_visual.run "$PHASE" --worker "${SLURM_PROCID:-0}" --batch 0 --endpoint "$endpoint"
fi
