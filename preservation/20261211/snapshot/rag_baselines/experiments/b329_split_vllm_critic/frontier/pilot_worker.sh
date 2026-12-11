#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-0}
pair_devices=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0,1}}
export HIP_VISIBLE_DEVICES=$pair_devices
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
export MIOPEN_USER_DB_PATH="$RUNTIME/miopen_$i/db" MIOPEN_CUSTOM_CACHE_DIR="$RUNTIME/miopen_$i/cache" TRITON_CACHE_DIR="$RUNTIME/triton_$i" PYTORCH_KERNEL_CACHE_PATH="$RUNTIME/kernels_$i" TORCH_EXTENSIONS_DIR="$RUNTIME/extensions_$i"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$TRITON_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH" "$TORCH_EXTENSIONS_DIR"
PY=/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python
if "$PY" -B -m systems.b329_split_vllm_critic.run done --task "$SLURM_ARRAY_TASK_ID" --worker "$i";then
 echo "Retain complete same-host paired window for worker$i without regeneration."
 exit 0
fi
"$PY" -B -m systems.b329_split_vllm_critic.run native --task "$SLURM_ARRAY_TASK_ID" --worker "$i" --model "$RUNTIME/model"
critic_device=${pair_devices%%,*}
generator_device=${pair_devices##*,}
test "$critic_device" != "$generator_device"
port=$((8400+i))
local_root=$RUNTIME/server_$i
mkdir -p "$local_root"/{home,hf,xdg,tmp,triton,torch,extensions,kernels,miopen}
export APPTAINERENV_HIP_VISIBLE_DEVICES=$generator_device
if [ "$SLURM_ARRAY_TASK_ID" -eq 2 ];then
 # Upstream compatibility workaround for the heterogeneous-config API;
 # isolated generator package overlay, never the native trained critic.
 export APPTAINERENV_PYTHONPATH="$PROJECT/experiments/b329_split_vllm_critic/deps/gemma_vllm_overlay"
fi
export APPTAINERENV_HF_HOME=$local_root/hf APPTAINERENV_XDG_CACHE_HOME=$local_root/xdg APPTAINERENV_TMPDIR=$local_root/tmp APPTAINERENV_TRITON_CACHE_DIR=$local_root/triton APPTAINERENV_TORCH_HOME=$local_root/torch APPTAINERENV_TORCH_EXTENSIONS_DIR=$local_root/extensions APPTAINERENV_PYTORCH_KERNEL_CACHE_PATH=$local_root/kernels APPTAINERENV_MIOPEN_USER_DB_PATH=$local_root/miopen APPTAINERENV_MIOPEN_CUSTOM_CACHE_DIR=$local_root/miopen APPTAINERENV_PYTHONDONTWRITEBYTECODE=1 APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_VLLM_NO_USAGE_STATS=1
serving_args=(--max-num-seqs 4 --enable-prefix-caching)
if [ "$SLURM_ARRAY_TASK_ID" -eq 1 ];then
 # The initial hybrid-model run failed repeated-answer parity. First isolate
 # batching/cache effects without changing any model, prompt, cap or policy.
 serving_args=(--max-num-seqs 1 --no-enable-prefix-caching)
fi
apptainer exec --unsquash --rocm --home "$local_root/home" --bind /lustre/orion/lrn088/scratch/faisalf:/lustre/orion/lrn088/scratch/faisalf --bind "$RUNTIME:$RUNTIME" "$RUNTIME/vllm.sif" \
 vllm serve "$RUNTIME/model" --host 127.0.0.1 --port "$port" --served-model-name scope-generator --tensor-parallel-size 1 --dtype bfloat16 --enforce-eager --max-model-len 32768 "${serving_args[@]}" --gpu-memory-utilization 0.85 --limit-mm-per-prompt.image 5 --default-chat-template-kwargs '{"enable_thinking": false}' \
 > "$PROJECT/experiments/b329_split_vllm_critic/logs/server_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${i}.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
"$PY" -B - "$port" "$server_pid" <<'PY'
import os,sys,time,urllib.request
port,pid=sys.argv[1:]
for _ in range(600):
 try:
  with urllib.request.urlopen('http://127.0.0.1:'+port+'/health',timeout=2) as response:
   if response.status==200:break
 except Exception:pass
 os.kill(int(pid),0);time.sleep(1)
else:raise TimeoutError('vLLM did not become ready within600seconds')
PY
export HIP_VISIBLE_DEVICES=$critic_device
"$PY" -B -m systems.b329_split_vllm_critic.run split --task "$SLURM_ARRAY_TASK_ID" --worker "$i" --model "$RUNTIME/model" --endpoint "http://127.0.0.1:$port"
