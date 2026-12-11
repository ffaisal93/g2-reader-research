#!/bin/bash
#SBATCH -J b81_ground_lf
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:15:00
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b81_agentic_2b_pilot/logs/grounder_lf_smoke_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b81_agentic_2b_pilot/logs/grounder_lf_smoke_%j.err

set -euo pipefail

SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
SYSTEM=$PROJECT/systems/b81_agentic_2b_pilot
EXPERIMENT=$PROJECT/experiments/b81_agentic_2b_pilot
OVERLAY=$SCRATCH/envs/b81_llamafactory/site-packages
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python
ENTRY=$SYSTEM/llamafactory_entry.py
MODEL=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/models_deploy/b47
OUTPUT=$EXPERIMENT/checkpoints/grounder_lf_smoke
RUNTIME=/tmp/b81_ground_lf_${SLURM_JOB_ID}

rm -rf "$OUTPUT" "$RUNTIME"
mkdir -p "$OUTPUT" "$EXPERIMENT/logs" "$RUNTIME"/{home,hf,xdg,tmp,triton,torch}

export HOME=$RUNTIME/home
export HF_HOME=$RUNTIME/hf
export HF_HUB_CACHE=$RUNTIME/hf/hub
export XDG_CACHE_HOME=$RUNTIME/xdg
export TMPDIR=$RUNTIME/tmp
export TORCH_HOME=$RUNTIME/torch
export TRITON_CACHE_DIR=$RUNTIME/triton
export PYTHONPATH=$OVERLAY:$SCRATCH/tools/LLaMA-Factory-b81/src:$SYSTEM
export PATH=$OVERLAY/bin:$SCRATCH/multilingual_uncertainty/.venv/bin:$PATH
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export OMP_NUM_THREADS=6
export FORCE_TORCHRUN=1
export NPROC_PER_NODE=8
export DISABLE_VERSION_CHECK=0
export SCRATCH PROJECT SYSTEM EXPERIMENT OVERLAY PY ENTRY MODEL OUTPUT RUNTIME

cd "$SYSTEM"
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash -c '
  set -euo pipefail
  if [ -n "${ROCR_VISIBLE_DEVICES:-}" ]; then
    export HIP_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES"
    unset ROCR_VISIBLE_DEVICES
  fi
  echo "Visible GPUs: ${HIP_VISIBLE_DEVICES:-all}"
  "$PY" "$ENTRY" train "$SYSTEM/grounder_smoke_lf.yaml"
'

test -s "$OUTPUT/adapter_model.safetensors"
test -s "$OUTPUT/adapter_config.json"

srun --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 --gpu-bind=closest bash -c '
  set -euo pipefail
  if [ -n "${ROCR_VISIBLE_DEVICES:-}" ]; then
    export HIP_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES"
    unset ROCR_VISIBLE_DEVICES
  fi
  "$PY" "$SYSTEM/reload_probe.py" \
    --model "$MODEL" \
    --adapter "$OUTPUT" \
    --record "$EXPERIMENT/data/pilot/validation.jsonl" \
    --output "$OUTPUT/RELOAD_PROBE.json"
'

test "$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$OUTPUT/RELOAD_PROBE.json")" = PASS
echo "B81 LLaMA-Factory grounder train-save-reload-generate smoke PASS"
