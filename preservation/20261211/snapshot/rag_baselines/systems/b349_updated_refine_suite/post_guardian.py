"""Finish timing/judging in one short shared allocation after full QA."""
import fcntl,os,subprocess,time,traceback
from systems.b349_updated_refine_suite.common import *
from systems.b349_updated_refine_suite.workflow import queue
plan=HERE/'POST_POOL_PLAN.json'
with (HERE/'POST_POOL_GUARDIAN.lock').open('a') as own_lock:
 fcntl.flock(own_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 atomic(HERE/'POST_POOL_GUARDIAN.json',dict(pid=os.getpid(),unix=time.time()))
 attempts=[];active_job=None
 while True:
  try:
   timing_done=len(list((HERE/'timing/q3vl_32b').glob('*.json')))==64
   grading_done=all((HERE/'benchmark_teacher'/('COMPLETE_'+str(i)+'.json')).exists() for i in range(8))
   if timing_done and grading_done:
    atomic(plan,dict(enabled=True,status='complete',attempts=attempts,unix=time.time()));break
   active={r[0] for r in queue()}
   if active_job and active_job+'_903' in active:time.sleep(10);continue
   if len(attempts)>=3:
    atomic(plan,dict(enabled=False,status='fallback_to_standard_jobs',attempts=attempts,unix=time.time()));break
   full_done=all(len(list((HERE/'benchmark'/f).glob('*.json')))==2271 for f in MODELS)
   if not full_done:time.sleep(10);continue
   with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    current=[r for r in queue() if 'gpu' in r[2].lower()]
    if any('extended' in r[3].split(',') for r in current) or sum(int(r[4]) for r in current)>15:
     time.sleep(1);continue
    result=subprocess.run(['sbatch','--parsable','--partition=extended','--nodes=10','--ntasks=20','--ntasks-per-node=2','--cpus-per-task=28','--time=01:00:00','--time-min=00:45:00','--array=903',str(HERE/'frontier/batch.sbatch')],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    active_job=result.stdout.strip().split(';')[0];attempts.append(dict(job=active_job,unix=time.time()))
    atomic(plan,dict(enabled=True,status='submitted',job=active_job,attempts=attempts,nodes=10,timing_nodes=8,judge_nodes=2,unix=time.time()));print(active_job,flush=True)
   time.sleep(10)
  except Exception:
   print(traceback.format_exc(),flush=True);time.sleep(10)
