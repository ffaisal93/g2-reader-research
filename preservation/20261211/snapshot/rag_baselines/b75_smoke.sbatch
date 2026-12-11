#!/bin/bash
#SBATCH -J b75_q35_smoke
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --chdir=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
#SBATCH -t 00:20:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/b75_qwen3vl32b_evidence_teacher_v1/logs/smoke_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/b75_qwen3vl32b_evidence_teacher_v1/logs/smoke_%j.err

set -euo pipefail
PROJECT=/lustre/orion/lrn088/scratch/faisalf/rag_baselines
OUT=$PROJECT/b75_qwen3vl32b_evidence_teacher_v1
mkdir -p "$OUT/logs" "$OUT/cache" "$OUT/tmp/$SLURM_JOB_ID"
export XDG_CACHE_HOME="$OUT/cache/xdg"
export HF_HOME="$OUT/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export TORCH_HOME="$OUT/cache/torch"
export TMPDIR="$OUT/tmp/$SLURM_JOB_ID"
export PYTHONNOUSERSITE=1
module load cray-python/3.11.7 rocm/6.4.2
source /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/activate
python - <<'PY'
import importlib.util,sys
print('python',sys.version,flush=True)
for n in ('torch','transformers','accelerate','PIL','safetensors'):
 print(n, bool(importlib.util.find_spec(n)),flush=True)
PY
python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 "$PROJECT/b75_smoke.py"
