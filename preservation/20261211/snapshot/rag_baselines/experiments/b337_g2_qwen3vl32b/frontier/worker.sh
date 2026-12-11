#!/bin/bash
set -euo pipefail
source "$RUNTIME/server_env.sh"
start_server
trap stop_server EXIT
export HIP_VISIBLE_DEVICES=${pair_devices%%,*}
if [ "${G2_PHASE:-}" = graphs ];then
 export G2_GRAPH_SERVER_POOL=1
 # All endpoints on this node serve the same frozen reader. Wait for every
 # server before distributing offline calls, including from oversized graphs.
 "$PY" -B - <<'PYPOOL'
import os,time,urllib.request
base=int(os.environ['G2_SERVER_PORT_BASE'])
pending=set(range(base,base+4));deadline=time.time()+600
while pending and time.time()<deadline:
 for port in list(pending):
  try:
   with urllib.request.urlopen('http://127.0.0.1:'+str(port)+'/health',timeout=2) as response:
    if response.status==200:pending.remove(port)
  except Exception:pass
 if pending:time.sleep(1)
if pending:raise TimeoutError('Graph server pool readiness failed: '+str(sorted(pending)))
PYPOOL
fi
if [ "${G2_SMOKE:-0}" = 1 ];then
 "$PY" -B -m systems.b337_g2_qwen3vl32b.smoke --worker "$i" --endpoint "$endpoint"
elif [ -z "${G2_PHASE:-}" ];then
 "$PY" -B -m systems.b337_g2_qwen3vl32b.pilot collect --task "$SLURM_ARRAY_TASK_ID" --worker "$i" --endpoint "$endpoint"
else
 "$PY" -B -m systems.b337_g2_qwen3vl32b.driver "$G2_PHASE" --task "$SLURM_ARRAY_TASK_ID" --worker "$i" --endpoint "$endpoint"
fi
if [ "${G2_PHASE:-}" = graphs ];then
 # Keep each model server alive until every document worker has finished.
 "$PY" -B - "$SLURM_JOB_ID" "$i" <<'PYDONE'
import sys,time
from pathlib import Path
folder=Path('/tmp/g2pool_'+sys.argv[1]);folder.mkdir(parents=True,exist_ok=True)
(folder/('done_'+sys.argv[2])).touch()
while not all((folder/('done_'+str(i))).exists() for i in range(4)):time.sleep(1)
PYDONE
fi
