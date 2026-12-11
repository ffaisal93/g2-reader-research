"""Verify a question-claim lock excludes a worker on another allocated node."""
import fcntl,json,socket,sys,time
from pathlib import Path
root=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b349_updated_refine_suite')
with (root/'locks/CROSS_NODE_CANARY.lock').open('a') as stream:
 if sys.argv[1]=='hold':
  fcntl.flock(stream,fcntl.LOCK_EX)
  (root/'CROSS_NODE_LOCK_HOLDER.json').write_text(json.dumps(dict(host=socket.gethostname(),unix=time.time())))
  print('Cross-node lock held',flush=True);time.sleep(45)
 else:
  owner=json.loads((root/'CROSS_NODE_LOCK_HOLDER.json').read_text());blocked=False
  try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:blocked=True
  result=dict(owner=owner,probe_host=socket.gethostname(),blocked=blocked,
   different_nodes=owner['host']!=socket.gethostname(),holder_age_seconds=time.time()-owner['unix'],unix=time.time())
  result['passed']=blocked and result['different_nodes'] and result['holder_age_seconds']<40
  (root/'CROSS_NODE_LOCK_TEST.json').write_text(json.dumps(result));print(json.dumps(result),flush=True)
