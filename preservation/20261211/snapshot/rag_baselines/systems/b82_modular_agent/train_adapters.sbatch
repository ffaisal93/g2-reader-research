#!/bin/bash
#SBATCH -J b82_adapter
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-4%5
#SBATCH -t 00:25:00
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b82_modular_agent/logs/train_%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b82_modular_agent/logs/train_%A_%a.err

set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
SYSTEM=$PROJECT/systems/b82_modular_agent
EXPERIMENT=$PROJECT/experiments/b82_modular_agent
OVERLAY=$SCRATCH/envs/b81_llamafactory/site-packages
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python
ENTRY=$PROJECT/systems/b81_agentic_2b_pilot/llamafactory_entry.py
TASKS=(search locate ask ground solve)
TASK=${TASKS[$SLURM_ARRAY_TASK_ID]}
CONFIG=$SYSTEM/${TASK}_lf.yaml
OUTPUT=$EXPERIMENT/adapters/$TASK
RUNTIME=/tmp/b82_${TASK}_${SLURM_JOB_ID}
mkdir -p "$OUTPUT" "$EXPERIMENT/logs" "$RUNTIME"/{home,hf,xdg,tmp,triton,torch}
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TORCH_HOME=$RUNTIME/torch TRITON_CACHE_DIR=$RUNTIME/triton
export PYTHONPATH=$OVERLAY:$SCRATCH/tools/LLaMA-Factory-b81/src:$PROJECT/systems/b81_agentic_2b_pilot
export PATH=$OVERLAY/bin:$SCRATCH/multilingual_uncertainty/.venv/bin:$PATH
export TOKENIZERS_PARALLELISM=false TRANSFORMERS_NO_ADVISORY_WARNINGS=1 OMP_NUM_THREADS=6
export FORCE_TORCHRUN=1 NPROC_PER_NODE=8
export PY ENTRY CONFIG
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash -c '
  set -euo pipefail
  if [ -n "${ROCR_VISIBLE_DEVICES:-}" ]; then export HIP_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES"; unset ROCR_VISIBLE_DEVICES; fi
  "$PY" "$ENTRY" train "$CONFIG"
'
test -s "$OUTPUT/adapter_model.safetensors"
cat > "$OUTPUT/B82_TASK_MANIFEST.json" <<EOF
{"status":"PASS","task":"$TASK","base":"$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/models_deploy/b47","job_id":"$SLURM_JOB_ID","array_task_id":$SLURM_ARRAY_TASK_ID}
EOF
echo "B82 adapter $TASK PASS"
