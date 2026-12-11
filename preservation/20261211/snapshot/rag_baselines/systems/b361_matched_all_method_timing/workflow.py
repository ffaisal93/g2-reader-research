"""Run all25 shards, resume partial work, and publish only after a complete audit."""
import fcntl,os,subprocess,time,traceback
from systems.b361_matched_all_method_timing.common import *
from systems.b361_matched_all_method_timing.report import report,audit

def queue():
 s=subprocess.check_output(['squeue','-h','-r','-u','faisalf','-o','%i|%T|%b|%P'],text=True)
 return [line.split('|') for line in s.splitlines() if line]

def main():
 definitions=[json.loads(p.read_text()) for p in sorted((HERE/'tasks').glob('*.json'))]
 with (HERE/'WORKFLOW.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   state=json.loads((HERE/'STATE.json').read_text())
   try:
    done={t['id'] for t in definitions if all((HERE/'full'/t['family']/stem(r)).exists() for r in assigned(t['family'],t['batch']))}
    q=queue();active={r[0] for r in q};running={i for s in state['submissions'] for i in s['ids'] if s['job']+'_'+str(i) in active}
    attempts={i:sum(i in s['ids'] for s in state['submissions']) for i in range(25)}
    exhausted=[i for i in attempts if attempts[i]>=6 and i not in done|running]
    if exhausted:raise RuntimeError('Retry limit: '+str(exhausted))
    candidates=sorted(set(range(25))-done-running,key=lambda i:(attempts[i],i))
    if candidates:
     with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as submitlock:
      fcntl.flock(submitlock,fcntl.LOCK_EX);gpu=[r for r in queue() if 'gpu' in r[2].lower()];ids=candidates[:max(0,25-len(gpu))]
      if ids:
       out=subprocess.run(['sbatch','--parsable','--array='+','.join(map(str,ids)),str(HERE/'frontier/batch.sbatch')],capture_output=True,text=True)
       assert out.returncode==0,out.stderr
       state['submissions'].append(dict(job=out.stdout.strip().split(';')[0],ids=ids,unix=time.time()))
    state.update(phase='measuring',completed_tasks=len(done),total_tasks=25,unix=time.time());atomic(HERE/'STATE.json',state)
    if time.time()-state.get('last_report',0)>60 or len(done)==25:
     completed=report();state['last_report']=time.time();atomic(HERE/'STATE.json',state)
     if completed:
      audit();subprocess.run([os.environ.get('TIMING_PYTHON','/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python'),str(ROOT/'papers/draft_refine_acl_20261030/scripts/refresh_matched_timing.py')],check=True);state.update(phase='complete',unix=time.time());atomic(HERE/'STATE.json',state)
      print('All five models and nine methods completed and audited.',flush=True);return
   except Exception:
    error=traceback.format_exc();print(error,flush=True);state.update(last_error=error,unix=time.time());atomic(HERE/'STATE.json',state)
    if 'Retry limit' in error:raise
   time.sleep(20)
if __name__=='__main__':main()
