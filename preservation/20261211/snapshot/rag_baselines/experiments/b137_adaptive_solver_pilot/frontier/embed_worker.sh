#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-0}
if [ -n "${ROCR_VISIBLE_DEVICES:-}" ];then export HIP_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES";unset ROCR_VISIBLE_DEVICES;fi
mkdir -p "$RUNTIME/home_$i"
exec apptainer exec --rocm --home "$RUNTIME/home_$i" --bind /lustre/orion/lrn088/scratch/faisalf:/lustre/orion/lrn088/scratch/faisalf --bind "$RUNTIME:$RUNTIME" "$RUNTIME/sandbox" python "$PROJECT/systems/b137_adaptive_solver_pilot/embed.py" --input "$PROJECT/experiments/b137_adaptive_solver_pilot/data/embedding_inputs.jsonl" --model /lustre/orion/lrn088/scratch/faisalf/models/bge-base-en-v1.5 --output "$PROJECT/experiments/b137_adaptive_solver_pilot/data/embeddings_$i.npz" --batch-size 32 --shard-index "$i" --num-shards 8
