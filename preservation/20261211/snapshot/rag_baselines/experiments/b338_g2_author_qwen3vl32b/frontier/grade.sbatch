#!/bin/bash
#SBATCH -J g2-author32-judge
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:30:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b338_g2_author_qwen3vl32b/logs/full-grade-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b338_g2_author_qwen3vl32b/logs/full-grade-%A_%a.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines
export RUNTIME=/tmp/g2grade_grade_$SLURM_JOB_ID
export SCOPE_CONTAINER=$ROOT/containers/scope_vllm_rocm_readonly_rootfs
judge_port=$("$ROOT/multilingual_uncertainty/.venv/bin/python" -B "$PROJECT/systems/b338_g2_author_qwen3vl32b/ports.py" "$SLURM_JOB_ID")
mkdir -p /tmp/g2grade_grade_$SLURM_JOB_ID
mkdir -p "$RUNTIME"/{home,hf,xdg,config,tmp,triton,torch,kernels,extensions,miopen,apptainer}
export PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg XDG_CONFIG_HOME=$RUNTIME/config TMPDIR=$RUNTIME/tmp APPTAINER_CACHEDIR=$RUNTIME/apptainer APPTAINER_TMPDIR=$RUNTIME/tmp OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export APPTAINERENV_HF_HOME=$HF_HOME APPTAINERENV_XDG_CACHE_HOME=$XDG_CACHE_HOME APPTAINERENV_XDG_CONFIG_HOME=$XDG_CONFIG_HOME APPTAINERENV_TMPDIR=/tmp/g2grade_grade_$SLURM_JOB_ID APPTAINERENV_AITER_JIT_DIR=$RUNTIME/aiter APPTAINERENV_PYTHONDONTWRITEBYTECODE=1 APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_VLLM_NO_USAGE_STATS=1 APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=$RUNTIME/inductor APPTAINERENV_TRITON_CACHE_DIR=$RUNTIME/triton APPTAINERENV_TORCH_HOME=$RUNTIME/torch APPTAINERENV_PYTORCH_KERNEL_CACHE_PATH=$RUNTIME/kernels APPTAINERENV_TORCH_EXTENSIONS_DIR=$RUNTIME/extensions APPTAINERENV_MIOPEN_USER_DB_PATH=$RUNTIME/miopen/db APPTAINERENV_MIOPEN_CUSTOM_CACHE_DIR=$RUNTIME/miopen/cache
srun --ntasks=1 --gpus-per-task=8 --cpus-per-task=56 --gpu-bind=closest bash "$PROJECT/experiments/b330_scope_deployment/frontier/teacher_gpu_entry.sh" apptainer exec --rocm --home "$RUNTIME/home" --bind "$ROOT:$ROOT" "$SCOPE_CONTAINER" vllm serve "$ROOT/models/Qwen-Qwen3.5-27B" --host 127.0.0.1 --port "$judge_port" --served-model-name Qwen3.5-27B --tensor-parallel-size 8 --dtype bfloat16 --enforce-eager --max-model-len 16384 --max-num-seqs 32 --gpu-memory-utilization 0.90 --limit-mm-per-prompt.image 0 --default-chat-template-kwargs '{"enable_thinking": false}' > "$PROJECT/experiments/b338_g2_author_qwen3vl32b/logs/teacher_${SLURM_JOB_ID}.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
PY=$ROOT/multilingual_uncertainty/.venv/bin/python
"$PY" -B - "$server_pid" "$judge_port" <<'PY'
import os,sys,time,urllib.request
for _ in range(600):
 try:
  with urllib.request.urlopen('http://127.0.0.1:'+sys.argv[2]+'/health',timeout=2) as r:
   if r.status==200:break
 except Exception:pass
 os.kill(int(sys.argv[1]),0);time.sleep(1)
else:raise TimeoutError('Offline teacher not ready')
PY
cd "$PROJECT"
"$PY" -B -m systems.b338_g2_author_qwen3vl32b.grade judge --shard-index "$SLURM_ARRAY_TASK_ID" --num-shards 8 --endpoint "http://127.0.0.1:$judge_port/v1/chat/completions"
