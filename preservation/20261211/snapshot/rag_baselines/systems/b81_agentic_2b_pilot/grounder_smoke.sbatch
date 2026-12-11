#!/bin/bash
#SBATCH -J b81_ground_smoke
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:20:00
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b81_agentic_2b_pilot/logs/grounder_smoke_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b81_agentic_2b_pilot/logs/grounder_smoke_%j.err
set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
SYSTEM=$PROJECT/systems/b81_agentic_2b_pilot
EXPERIMENT=$PROJECT/experiments/b81_agentic_2b_pilot
MODEL=$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/models_deploy/b47
DATA=$EXPERIMENT/data/pilot
OUTPUT=$EXPERIMENT/checkpoints/grounder_smoke
SIF=$SCRATCH/containers/vllm-rocm7.14.1-v0.23.0.sif
RUNTIME=/tmp/b81_ground_smoke_${SLURM_JOB_ID}
rm -rf "$OUTPUT"
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp,triton,apptainer} "$OUTPUT" "$EXPERIMENT/logs"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp
export TRITON_CACHE_DIR=$RUNTIME/triton APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp
export OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false TRANSFORMERS_NO_ADVISORY_WARNINGS=1
cd "$SYSTEM"
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash -c '
  set -euo pipefail
  if [ -n "${ROCR_VISIBLE_DEVICES:-}" ]; then export HIP_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES"; unset ROCR_VISIBLE_DEVICES; fi
  apptainer exec --rocm --home "$HOME" --bind /lustre/orion/lrn088/scratch/faisalf:/lustre/orion/lrn088/scratch/faisalf \
    "'$SIF'" torchrun --standalone --nproc_per_node=8 "'$SYSTEM'/train_grounder.py" \
      --model "'$MODEL'" --train "'$DATA'/train.jsonl" --validation "'$DATA'/validation.jsonl" \
      --output "'$OUTPUT'" --max-steps 2 --train-limit 16 --validation-limit 2
'
srun --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 --gpu-bind=closest bash -c '
  set -euo pipefail
  if [ -n "${ROCR_VISIBLE_DEVICES:-}" ]; then export HIP_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES"; unset ROCR_VISIBLE_DEVICES; fi
  apptainer exec --rocm --home "$HOME" --bind /lustre/orion/lrn088/scratch/faisalf:/lustre/orion/lrn088/scratch/faisalf \
    "'$SIF'" python "'$SYSTEM'/reload_probe.py" --model "'$MODEL'" --adapter "'$OUTPUT'/adapter" \
      --record "'$DATA'/validation.jsonl" --output "'$OUTPUT'/RELOAD_PROBE.json"
'
test "$(python3 -c 'import json; print(json.load(open("'$OUTPUT'/RELOAD_PROBE.json"))["status"])')" = PASS
echo "B81 grounder train-save-reload-generate smoke PASS"
