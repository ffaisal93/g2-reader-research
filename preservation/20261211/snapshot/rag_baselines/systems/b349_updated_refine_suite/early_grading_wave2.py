"""Grade the four finished smaller models while the 32B checker is fitted."""
import fcntl,subprocess,time
from systems.b349_updated_refine_suite.common import *
from systems.b349_updated_refine_suite.workflow import queue
marker=HERE/'EARLY_GRADING_WAVE2.json'
with (HERE/'EARLY_GRADING_WAVE2.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if marker.exists():raise SystemExit()
 for batch in range(2):atomic(HERE/'tasks'/(str(900+batch)+'.json'),dict(id=900+batch,phase='grade',family='q3',batch=batch,batches=2,early_pass=True))
 while True:
  ready=all(len(list((HERE/'benchmark'/f).glob('*.json')))==2271 for f in ['q3','q35','q35_4b','gemma4_e4b'])
  if ready:
   with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as submit_lock:
    fcntl.flock(submit_lock,fcntl.LOCK_EX)
    current=[r for r in queue() if 'gpu' in r[2].lower()]
    if sum(int(r[4]) for r in current)<=23:
     result=subprocess.run(['sbatch','--parsable','--export=ALL,B349_PARTIAL_GRADE=1,B349_PARTIAL_GRADE_SHARDS=2','--time=45','--array=900,901',str(HERE/'frontier/batch.sbatch')],capture_output=True,text=True)
     assert result.returncode==0,result.stderr
     atomic(marker,dict(job=result.stdout.strip(),unix=time.time(),purpose='Two early half-question grading shards; final eight shards and final audit remain required.'))
     print(result.stdout,flush=True);break
  time.sleep(55)
