"""Try a shared extended-partition allocation within the same25-node budget."""
import fcntl,subprocess,time
from systems.b349_updated_refine_suite.common import *
from systems.b349_updated_refine_suite.workflow import queue
with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 rows=queue();current=sum(int(r[4]) for r in rows if 'gpu' in r[2].lower())
 pending=sorted((r[0] for r in rows if r[0].startswith('6084956_') and r[1]=='PENDING'),reverse=True)[:10]
 assert len(pending)==10 and current<=25,(pending,current)
 subprocess.run(['scancel',*pending],check=True)
 for _ in range(25):
  used=sum(int(r[4]) for r in queue() if 'gpu' in r[2].lower())
  if used<=15:break
  time.sleep(1)
 assert used<=15,used
 result=subprocess.run(['sbatch','--parsable','--partition=extended','--nodes=10','--ntasks=20','--ntasks-per-node=2','--cpus-per-task=28','--time=02:00:00','--time-min=01:30:00','--array=902',str(HERE/'frontier/batch.sbatch')],capture_output=True,text=True)
 assert result.returncode==0,result.stderr
 atomic(HERE/'NODE_POOL_SUBMISSION.json',dict(job=result.stdout.strip(),cancelled_pending=pending,nodes=10,workers_per_node=2,global_batching_unchanged=True,old_extended_job='6084961_176',status='probe_pending',unix=time.time()))
 print(result.stdout,flush=True)
