#!/bin/bash
set -euo pipefail
source "$RUNTIME/server_env.sh"
start_server
trap stop_server EXIT
export HIP_VISIBLE_DEVICES=${pair_devices%%,*}
if [ "$G2_PHASE" != full ];then
 export G2_GRAPH_SERVER_POOL=1
 "$PY" -B - <<'PYPOOL'
import os,time,urllib.request
base=int(os.environ['G2_SERVER_PORT_BASE']);pending=set(range(base,base+4));deadline=time.time()+600
while pending and time.time()<deadline:
 for port in list(pending):
  try:
   with urllib.request.urlopen('http://127.0.0.1:'+str(port)+'/health',timeout=2) as r:
    if r.status==200:pending.remove(port)
  except Exception:pass
 if pending:time.sleep(1)
if pending:raise TimeoutError('All four TP2 servers must be ready')
PYPOOL
fi
"$PY" -B -m systems.b340_global_content_graph.driver "$G2_PHASE" --iteration "$G2_ITERATION" --task "$SLURM_ARRAY_TASK_ID" --worker "$i" --endpoint "$endpoint"
if [ "$G2_PHASE" != full ];then
 # Graph workers share all four endpoints; keep each alive until peers finish.
 "$PY" -B - "$SLURM_JOB_ID" "$i" <<'PYDONE'
import sys,time
from pathlib import Path
folder=Path('/tmp/b340pool_'+sys.argv[1]);folder.mkdir(parents=True,exist_ok=True)
(folder/('done_'+sys.argv[2])).touch()
while not all((folder/('done_'+str(i))).exists() for i in range(4)):time.sleep(1)
PYDONE
fi
