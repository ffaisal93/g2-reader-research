#!/bin/bash
#SBATCH -J b81_reload_lf
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:08:00
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b81_agentic_2b_pilot/logs/reload_lf_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b81_agentic_2b_pilot/logs/reload_lf_%j.err

set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
SYSTEM=$PROJECT/systems/b81_agentic_2b_pilot
EXPERIMENT=$PROJECT/experiments/b81_agentic_2b_pilot
OVERLAY=$SCRATCH/envs/b81_llamafactory/site-packages
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python
MODEL=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/models_deploy/b47
OUTPUT=$EXPERIMENT/checkpoints/grounder_lf_smoke
RUNTIME=/tmp/b81_reload_lf_${SLURM_JOB_ID}
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,torch} "$EXPERIMENT/logs"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TORCH_HOME=$RUNTIME/torch
export PYTHONPATH=$OVERLAY:$SCRATCH/tools/LLaMA-Factory-b81/src:$SYSTEM
export PATH=$OVERLAY/bin:$SCRATCH/multilingual_uncertainty/.venv/bin:$PATH
export TOKENIZERS_PARALLELISM=false
export PY SYSTEM EXPERIMENT MODEL OUTPUT
test -s "$OUTPUT/adapter_model.safetensors"
srun --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 --gpu-bind=closest bash -c '
  set -euo pipefail
  if [ -n "${ROCR_VISIBLE_DEVICES:-}" ]; then export HIP_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES"; unset ROCR_VISIBLE_DEVICES; fi
  "$PY" "$SYSTEM/reload_probe.py" --model "$MODEL" --adapter "$OUTPUT" \
    --record "$EXPERIMENT/data/pilot/validation.jsonl" --output "$OUTPUT/RELOAD_PROBE.json"
'
test "$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$OUTPUT/RELOAD_PROBE.json")" = PASS
echo "B81 LLaMA-Factory adapter reload and held-out generation PASS"
