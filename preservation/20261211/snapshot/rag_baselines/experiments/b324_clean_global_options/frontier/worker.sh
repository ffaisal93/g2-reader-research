#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-0}
export HIP_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0}}
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
export MIOPEN_USER_DB_PATH="$RUNTIME/miopen_$i/db" MIOPEN_CUSTOM_CACHE_DIR="$RUNTIME/miopen_$i/cache" TRITON_CACHE_DIR="$RUNTIME/triton_$i" PYTORCH_KERNEL_CACHE_PATH="$RUNTIME/torch_kernels_$i" TORCH_EXTENSIONS_DIR="$RUNTIME/extensions_$i"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$TRITON_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH" "$TORCH_EXTENSIONS_DIR"
extra=()
while IFS= read -r smoke_id;do
 if [[ "$smoke_id" == "${SLURM_ARRAY_JOB_ID:-none}" ]];then extra=(--smoke);fi
done < "$PROJECT/experiments/b324_clean_global_options/SMOKE_ARRAY_IDS.txt"
exec /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -B -m systems.b324_clean_global_options.run generate --family "$FAMILY" --model "$RUNTIME/model" --shard-index "$((8*NODE_SHARD+i))" "${extra[@]}"
