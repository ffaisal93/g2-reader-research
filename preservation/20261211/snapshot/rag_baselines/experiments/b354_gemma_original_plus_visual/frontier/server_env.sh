#!/bin/bash
# Sourced from an immutable per-job copy. No container extraction in /tmp.
i=${SLURM_LOCALID:-0}
pair_devices=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0,1}}
export HIP_VISIBLE_DEVICES=$pair_devices
unset ROCR_VISIBLE_DEVICES MIOPEN_FIND_MODE MIOPEN_FIND_ENFORCE
native_cache=/tmp/original354_${SLURM_JOB_ID}_${i}/native
export TMPDIR=$native_cache/tmp TORCHINDUCTOR_CACHE_DIR=$native_cache/inductor
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR"
export MIOPEN_USER_DB_PATH=$native_cache/miopen/db MIOPEN_CUSTOM_CACHE_DIR=$native_cache/miopen/cache TRITON_CACHE_DIR=$native_cache/triton PYTORCH_KERNEL_CACHE_PATH=$native_cache/kernels TORCH_EXTENSIONS_DIR=$native_cache/extensions XDG_CONFIG_HOME=$native_cache/config
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$TRITON_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$XDG_CONFIG_HOME"
PY=/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python
export G2_SERVER_PORT_BASE=$("$PY" -B "$PROJECT/systems/b349_updated_refine_suite/ports.py" "$SLURM_JOB_ID")
port=$((G2_SERVER_PORT_BASE+i))
endpoint=http://127.0.0.1:$port
server_pid=''

start_server(){
 local_root=/tmp/original354_${SLURM_JOB_ID}_${i}/server
 socket_tmp=/tmp/original354_${SLURM_JOB_ID}_$i
 mkdir -p "$socket_tmp"
 export APPTAINERENV_AITER_JIT_DIR=$local_root/aiter
 seed_family=q3
 case "$FAMILY_INDEX" in 1) seed_family=q35;;2) seed_family=gemma4_e4b;;esac
 for cache_part in aiter triton;do
  mkdir -p "$local_root/$cache_part"
  cp -a "$PROJECT/experiments/b330_scope_deployment/kernel_seed/$seed_family/$cache_part/." "$local_root/$cache_part/"
 done
 "$PY" -B - "$local_root/triton" <<'PYREBASE'
import json,pathlib,sys
root=pathlib.Path(sys.argv[1])
def rebase(v):
 if isinstance(v,str) and v.startswith('/') and '/triton/' in v:return str(root/v.split('/triton/',1)[1])
 if isinstance(v,dict):return {k:rebase(x) for k,x in v.items()}
 if isinstance(v,list):return [rebase(x) for x in v]
 return v
for p in root.rglob('*.json'):
 try:
  v=json.loads(p.read_text());w=rebase(v)
  if v!=w:p.write_text(json.dumps(w))
 except (ValueError,UnicodeError):pass
PYREBASE
 mkdir -p "$local_root"/{home,hf,xdg,config,tmp,triton,torch,extensions,kernels,miopen,hip}
 export APPTAINERENV_HIP_VISIBLE_DEVICES=$generator_devices
 # Give each of the eight independent servers a distinct internal-port range.
 # Concurrent ephemeral-port discovery can otherwise race during startup.
 export APPTAINERENV_VLLM_PORT=$((26000+i*128))
 export APPTAINERENV_PYTHONPATH=$PROJECT
 export APPTAINERENV_SCOPE_GEMMA_BOS_FIX=0
 if [ "$FAMILY_INDEX" -eq 2 ];then
  export APPTAINERENV_PYTHONPATH="$PROJECT/experiments/b329_split_vllm_critic/deps/gemma_vllm_overlay:$PROJECT"
  export APPTAINERENV_SCOPE_GEMMA_BOS_FIX=0
 fi
 export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=$local_root/inductor
 export APPTAINERENV_HF_HOME=$local_root/hf APPTAINERENV_XDG_CACHE_HOME=$local_root/xdg APPTAINERENV_XDG_CONFIG_HOME=$local_root/config APPTAINERENV_VLLM_CONFIG_ROOT=$local_root/config APPTAINERENV_TMPDIR=$socket_tmp APPTAINERENV_TRITON_CACHE_DIR=$local_root/triton APPTAINERENV_TORCH_HOME=$local_root/torch APPTAINERENV_TORCH_EXTENSIONS_DIR=$local_root/extensions APPTAINERENV_PYTORCH_KERNEL_CACHE_PATH=$local_root/kernels APPTAINERENV_MIOPEN_USER_DB_PATH=$local_root/miopen APPTAINERENV_MIOPEN_CUSTOM_CACHE_DIR=$local_root/miopen APPTAINERENV_HIP_CACHE_DIR=$local_root/hip APPTAINERENV_PYTHONDONTWRITEBYTECODE=1 APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_VLLM_NO_USAGE_STATS=1
 serving_args=(--max-num-seqs 4 --enable-prefix-caching)
 if [ "$FAMILY_INDEX" -eq 2 ] && [ "${GEMMA_NATIVE_TEMPLATE:-1}" -eq 1 ];then serving_args+=(--chat-template "$PROJECT/experiments/b330_scope_deployment/frontier/gemma_native_system.jinja");fi
 if [ "$FAMILY_INDEX" -eq 1 ];then
  serving_args=(--max-num-seqs 1 --no-enable-prefix-caching)
  if [ "${G2_PHASE:-}" = graphs ];then
   # Offline throughput can batch requests; online measurements retain seqs=1.
   serving_args=(--max-num-seqs 4 --no-enable-prefix-caching)
  fi
 fi
 apptainer exec --rocm --home "$local_root/home" --pwd "$PROJECT" --bind /lustre/orion/lrn088/scratch/faisalf:/lustre/orion/lrn088/scratch/faisalf "$SCOPE_CONTAINER" \
  python -B -m systems.b330_scope_deployment.vllm_entry serve "$MODEL_PATH" --host 127.0.0.1 --port "$port" --served-model-name scope-generator --tensor-parallel-size "$SUITE_TP" --dtype bfloat16 --enforce-eager --max-model-len 32768 "${serving_args[@]}" --gpu-memory-utilization 0.85 --limit-mm-per-prompt.image 5 --default-chat-template-kwargs '{"enable_thinking": false}' \
  > "$PROJECT/experiments/b354_gemma_original_plus_visual/logs/server_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${i}_${SLURMD_NODENAME:-local}.log" 2>&1 &
 server_pid=$!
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
}

stop_server(){
 if [ -n "$server_pid" ];then
  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
  server_pid=''
 fi
}
trap stop_server EXIT
