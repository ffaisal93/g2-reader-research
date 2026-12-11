#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-0}
export MIOPEN_USER_DB_PATH="$RUNTIME/miopen_$i/db" MIOPEN_CUSTOM_CACHE_DIR="$RUNTIME/miopen_$i/cache"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
export MIOPEN_FIND_MODE=FAST MIOPEN_FIND_ENFORCE=NONE
if [ -n "${ROCR_VISIBLE_DEVICES:-}" ];then export HIP_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES";unset ROCR_VISIBLE_DEVICES;fi
families=(q3 q35 gemma4_e4b q3 q35 gemma4_e4b q3 q35)
models=(Qwen-Qwen3-VL-2B-Instruct Qwen-Qwen3.5-2B google-gemma-4-E4B-it Qwen-Qwen3-VL-2B-Instruct Qwen-Qwen3.5-2B google-gemma-4-E4B-it Qwen-Qwen3-VL-2B-Instruct Qwen-Qwen3.5-2B)
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python "$PROJECT/systems/b138_state_aware_cascade/runner.py" --family "${families[$i]}" --model "$RUNTIME/${models[$i]}" --index "$i" --smoke
