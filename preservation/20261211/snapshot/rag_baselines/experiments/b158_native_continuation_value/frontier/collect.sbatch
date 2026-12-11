#!/bin/bash
#SBATCH -J native-continuation-value
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --array=0-19
#SBATCH -t 00:12:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b158_native_continuation_value/logs/collect-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b158_native_continuation_value/logs/collect-%A_%a.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines RUNTIME=/tmp/b158_continuation_$SLURM_JOB_ID
TASK=$SLURM_ARRAY_TASK_ID
if ((TASK<6));then MODEL_INDEX=0;export NODE=$TASK CASCADE_SHARDS=24
elif ((TASK<12));then MODEL_INDEX=1;export NODE=$((TASK-6)) CASCADE_SHARDS=24
else MODEL_INDEX=2;export NODE=$((TASK-12)) CASCADE_SHARDS=32;fi
FAMILIES=(q3 q35 gemma4_e4b)
MODELS=(Qwen-Qwen3-VL-2B-Instruct Qwen-Qwen3.5-2B google-gemma-4-E4B-it)
export FAMILY=${FAMILIES[$MODEL_INDEX]}
export COLLECT_DEADLINE_UNIX=$(($(date +%s)+600))
mkdir -p "$RUNTIME"/{hf,xdg,tmp,triton,torch}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
# Do not stage another model onto a late node when all remaining questions are
# already being processed. The coordinator clears orphan claims only after the
# previous array is terminal, before a resume of genuinely missing outputs.
if ! "$ROOT/multilingual_uncertainty/.venv/bin/python" - <<'PY'
import json,os,pathlib,sys
p=pathlib.Path(os.environ['PROJECT'])/'experiments/b158_native_continuation_value'
family=os.environ['FAMILY'];done={v.stem for v in (p/'reference'/family).glob('*.json')}
busy={v.name for v in (p/'claims'/family).glob('*') if v.is_dir()}
available=max(0,128-len(done|busy))
print(json.dumps(dict(family=family,unclaimed_questions=available,skip_model_staging=available==0)),flush=True)
sys.exit(0 if available else 1)
PY
then exit 0;fi
cp -a "$ROOT/models/${MODELS[$MODEL_INDEX]}" "$RUNTIME/model"
srun --kill-on-bad-exit=1 --ntasks=4 --gpus-per-task=2 --cpus-per-task=14 --gpu-bind=closest bash "$PROJECT/experiments/b158_native_continuation_value/frontier/worker.sh"
