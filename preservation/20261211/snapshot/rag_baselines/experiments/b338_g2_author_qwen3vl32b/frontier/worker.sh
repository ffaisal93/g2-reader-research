#!/bin/bash
set -euo pipefail
export TIKTOKEN_CACHE_DIR=/lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b337_g2_qwen3vl32b/tiktoken_cache
source "$RUNTIME/server_env.sh"
start_server
export HIP_VISIBLE_DEVICES=${pair_devices%%,*}
embed_port=$((G2_SERVER_PORT_BASE+16+i))
embed_endpoint=http://127.0.0.1:$embed_port
"$PY" -u -B -m systems.b338_g2_author_qwen3vl32b.embedding_server --port "$embed_port" > "$PROJECT/experiments/b338_g2_author_qwen3vl32b/logs/embed_${SLURM_JOB_ID}_${i}.log" 2>&1 &
embed_pid=$!
cleanup(){ kill "$embed_pid" 2>/dev/null || true; wait "$embed_pid" 2>/dev/null || true; stop_server; }
trap cleanup EXIT
"$PY" -B - "$embed_port" "$embed_pid" <<'PYREADY'
import os,sys,time,urllib.request
for _ in range(600):
 try:
  with urllib.request.urlopen('http://127.0.0.1:'+sys.argv[1]+'/health',timeout=2) as r:
   if r.status==200:break
 except Exception:pass
 os.kill(int(sys.argv[2]),0);time.sleep(1)
else:raise TimeoutError('Local BGE server did not start')
PYREADY
phase=$G2_PHASE
if [ "${G2_SMOKE:-0}" = 1 ];then phase=smoke;fi
"$PY" -u -B -m systems.b338_g2_author_qwen3vl32b.worker "$phase" --task "$SLURM_ARRAY_TASK_ID" --worker "$i" --endpoint "$endpoint" --embed-endpoint "$embed_endpoint"
