#!/bin/bash
set -euo pipefail
PY=/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python
EXP=$PROJECT/experiments/b349_updated_refine_suite
port=$("$PY" -B "$PROJECT/systems/b349_updated_refine_suite/ports.py" "$SLURM_JOB_ID")
export APPTAINERENV_HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES
export APPTAINERENV_PYTHONPATH=$PROJECT APPTAINERENV_PYTHONDONTWRITEBYTECODE=1 APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_VLLM_NO_USAGE_STATS=1
export APPTAINERENV_HF_HOME=$HF_HOME APPTAINERENV_XDG_CACHE_HOME=$XDG_CACHE_HOME APPTAINERENV_XDG_CONFIG_HOME=$XDG_CONFIG_HOME APPTAINERENV_TMPDIR=$TMPDIR APPTAINERENV_TRITON_CACHE_DIR=$TRITON_CACHE_DIR APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=$TORCHINDUCTOR_CACHE_DIR APPTAINERENV_AITER_JIT_DIR=$RUNTIME/aiter_${SLURMD_NODENAME:-local}
mkdir -p "$RUNTIME/home"
teacher_sequences=8
if [ "$PHASE" = source_teacher ];then teacher_sequences=32;fi
apptainer exec --rocm --home "$RUNTIME/home" --pwd "$PROJECT" --bind /lustre/orion/lrn088/scratch/faisalf:/lustre/orion/lrn088/scratch/faisalf "$SCOPE_CONTAINER" python -B -m systems.b330_scope_deployment.vllm_entry serve /lustre/orion/lrn088/scratch/faisalf/models/Qwen-Qwen3.5-27B --host 127.0.0.1 --port "$port" --served-model-name Qwen3.5-27B --tensor-parallel-size 8 --dtype bfloat16 --enforce-eager --max-model-len 32768 --max-num-seqs "$teacher_sequences" --gpu-memory-utilization 0.90 --limit-mm-per-prompt.image 5 --default-chat-template-kwargs '{"enable_thinking": false}' > "$EXP/logs/teacher_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${SLURMD_NODENAME:-local}.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
"$PY" -B - "$server_pid" "$port" <<'PYREADY'
import os,sys,time,urllib.request
for _ in range(900):
 try:
  with urllib.request.urlopen('http://127.0.0.1:'+sys.argv[2]+'/health',timeout=2) as r:
   if r.status==200:break
 except Exception:pass
 os.kill(int(sys.argv[1]),0);time.sleep(1)
else:raise TimeoutError('Offline teacher startup failed')
PYREADY
if [ "$PHASE" = source_teacher ];then
 "$PY" -u -B -m systems.b349_updated_refine_suite.teacher --family "$BASE_FAMILY" --batch "$BATCH" --endpoint "http://127.0.0.1:$port/v1/chat/completions"
elif [ "${B349_POOLED_GRADING:-0}" = 1 ];then
 "$PY" -u -B -m systems.b349_updated_refine_suite.pooled_grading --endpoint "http://127.0.0.1:$port/v1/chat/completions"
else
 "$PY" -u -B -m systems.b349_updated_refine_suite.evaluation_teacher --batch "$BATCH" --endpoint "http://127.0.0.1:$port/v1/chat/completions"
fi
