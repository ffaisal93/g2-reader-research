#!/bin/bash
set -euo pipefail
i=${SLURM_LOCALID:-0}
pair_devices=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0,1}}
export HIP_VISIBLE_DEVICES=$pair_devices
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
export MIOPEN_USER_DB_PATH=$RUNTIME/miopen_$i/db MIOPEN_CUSTOM_CACHE_DIR=$RUNTIME/miopen_$i/cache TRITON_CACHE_DIR=$RUNTIME/triton_$i PYTORCH_KERNEL_CACHE_PATH=$RUNTIME/kernels_$i TORCH_EXTENSIONS_DIR=$RUNTIME/extensions_$i
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$TRITON_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH" "$TORCH_EXTENSIONS_DIR"
case "$i" in
 0) MODEL=Qwen-Qwen3-VL-2B-Instruct;;
 1) MODEL=Qwen-Qwen3.5-2B;;
 2|3) MODEL=google-gemma-4-E4B-it;;
esac
port=$((8500+i));local_root=$RUNTIME/server_$i
mkdir -p "$local_root"/{home,hf,xdg,tmp,triton,torch,extensions,kernels,miopen}
export APPTAINERENV_HIP_VISIBLE_DEVICES=${pair_devices##*,}
export APPTAINERENV_PYTHONPATH=$PROJECT
if [ "$i" -ge 2 ];then
 export APPTAINERENV_PYTHONPATH="$PROJECT/experiments/b329_split_vllm_critic/deps/gemma_vllm_overlay:$PROJECT"
fi
export APPTAINERENV_SCOPE_GEMMA_BOS_FIX=0
if [ "$i" -eq 3 ];then export APPTAINERENV_SCOPE_GEMMA_BOS_FIX=1;fi
export APPTAINERENV_HF_HOME=$local_root/hf APPTAINERENV_XDG_CACHE_HOME=$local_root/xdg APPTAINERENV_TMPDIR=$local_root/tmp APPTAINERENV_TRITON_CACHE_DIR=$local_root/triton APPTAINERENV_TORCH_HOME=$local_root/torch APPTAINERENV_TORCH_EXTENSIONS_DIR=$local_root/extensions APPTAINERENV_PYTORCH_KERNEL_CACHE_PATH=$local_root/kernels APPTAINERENV_MIOPEN_USER_DB_PATH=$local_root/miopen APPTAINERENV_MIOPEN_CUSTOM_CACHE_DIR=$local_root/miopen APPTAINERENV_PYTHONDONTWRITEBYTECODE=1 APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_VLLM_NO_USAGE_STATS=1
args=(--max-num-seqs 4 --enable-prefix-caching)
if [ "$i" -eq 1 ];then args=(--max-num-seqs 1 --no-enable-prefix-caching);fi
apptainer exec --unsquash --rocm --home "$local_root/home" --bind /lustre/orion/lrn088/scratch/faisalf:/lustre/orion/lrn088/scratch/faisalf --bind "$RUNTIME:$RUNTIME" "$RUNTIME/vllm.sif" \
 python -B -m systems.b330_scope_deployment.vllm_entry serve "$RUNTIME/$MODEL" --host 127.0.0.1 --port "$port" --served-model-name scope-generator --tensor-parallel-size 1 --dtype bfloat16 --enforce-eager --max-model-len 32768 "${args[@]}" --gpu-memory-utilization 0.85 --limit-mm-per-prompt.image 5 --default-chat-template-kwargs '{"enable_thinking": false}' \
 > "$PROJECT/experiments/b330_scope_deployment/logs/alignment_server_${SLURM_JOB_ID}_${i}.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
PY=/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python
"$PY" -B - "$port" "$server_pid" <<'PY'
import os,sys,time,urllib.request
port,pid=sys.argv[1:]
for _ in range(600):
 try:
  with urllib.request.urlopen('http://127.0.0.1:'+port+'/health',timeout=2) as response:
   if response.status==200:break
 except Exception:pass
 os.kill(int(pid),0);time.sleep(1)
else:raise TimeoutError('Server readiness timeout')
PY
"$PY" -B -m systems.b330_scope_deployment.audit collect --worker "$i" --model "$RUNTIME/$MODEL" --endpoint "http://127.0.0.1:$port"
