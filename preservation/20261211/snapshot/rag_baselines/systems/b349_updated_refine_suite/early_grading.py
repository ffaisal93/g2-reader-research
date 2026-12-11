"""One early grading pass; complete final grading remains controller-owned."""
import fcntl,subprocess,time
from systems.b349_updated_refine_suite.common import *
from systems.b337_g2_qwen3vl32b.workflow import queue
marker=HERE/'EARLY_GRADING.json'
with (HERE/'EARLY_GRADING.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if marker.exists():raise SystemExit()
 atomic(HERE/'tasks/1000.json',dict(id=1000,phase='grade',family='q3',batch=0,batches=1,early_pass=True))
 while True:
  with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as submit_lock:
   fcntl.flock(submit_lock,fcntl.LOCK_EX)
   current=[r for r in queue() if 'gpu' in r[2].lower()]
   if len(current)<25:
    result=subprocess.run(['sbatch','--parsable','--export=ALL,B349_PARTIAL_GRADE=1','--time=45','--array=1000',str(HERE/'frontier/batch.sbatch')],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    atomic(marker,dict(job=result.stdout.strip(),unix=time.time(),purpose='Grade only already available benchmark outputs; no completion marker, final eight shards still required.'))
    print(result.stdout,flush=True);break
  time.sleep(55)
