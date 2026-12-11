#!/bin/bash
#SBATCH -J b81_merge_reg
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:10:00
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b81_agentic_2b_pilot/logs/merge_region_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b81_agentic_2b_pilot/logs/merge_region_%j.err

set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
EXPERIMENT=$PROJECT/experiments/b81_agentic_2b_pilot
OVERLAY=$SCRATCH/envs/b81_llamafactory/site-packages
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python
BASE=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/models_deploy/b47
ADAPTER=$EXPERIMENT/checkpoints/grounder_region
OUTPUT=$EXPERIMENT/models/grounder_region_merged
SCRIPT=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/tools/merge_lora.py
RUNTIME=/tmp/b81_merge_region_${SLURM_JOB_ID}
mkdir -p "$OUTPUT" "$RUNTIME"/{home,hf,xdg,tmp,torch} "$EXPERIMENT/logs"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TORCH_HOME=$RUNTIME/torch
export PYTHONPATH=$OVERLAY:$SCRATCH/tools/LLaMA-Factory-b81/src
export PATH=$OVERLAY/bin:$SCRATCH/multilingual_uncertainty/.venv/bin:$PATH
export PY BASE ADAPTER OUTPUT SCRIPT
srun --ntasks=1 --gpus-per-task=1 --cpus-per-task=32 --gpu-bind=closest bash -c '
  set -euo pipefail
  if [ -n "${ROCR_VISIBLE_DEVICES:-}" ]; then export HIP_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES"; unset ROCR_VISIBLE_DEVICES; fi
  "$PY" "$SCRIPT" --base "$BASE" --adapter "$ADAPTER" --output "$OUTPUT"
'
test -s "$OUTPUT/model.safetensors"
test -s "$OUTPUT/MERGE_MANIFEST.json"
echo "B81 relevant-page adapter merge PASS"
