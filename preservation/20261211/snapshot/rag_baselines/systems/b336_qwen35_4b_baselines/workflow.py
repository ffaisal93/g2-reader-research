"""Smoke-gated fixed-baseline evaluation, reserving two GPU slots for G2 probes."""
import fcntl,json,time,subprocess,traceback
from pathlib import Path
from systems.b336_qwen35_4b_baselines.run import ROOT,HERE,FAMILIES,METHODS,read,atomic,stem
from systems.b335_g2_qwen35_4b.workflow import queue
GRADE_SHARDS=8

def submit(script,indices):
 with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);current=[r for r in queue() if 'gpu' in r[2].lower()];indices=indices[:max(0,23-len(current))]
  if not indices:return None
  result=subprocess.run(['sbatch','--parsable','--array='+','.join(map(str,indices)),str(HERE/'frontier'/script)],text=True,capture_output=True)
  if result.returncode:raise RuntimeError(result.stderr)
  return dict(job=result.stdout.strip().split(';')[0],indices=indices,unix=time.time())
def stage(state,name,total,done,active,script):
 subs=state.setdefault(name+'_submissions',[]);running={i for r in subs for i in r['indices'] if r['job']+'_'+str(i) in active};attempts={i:sum(i in r['indices'] for r in subs) for i in range(total)}
 failed=[i for i in range(total) if i not in done and i not in running and attempts[i]>=5]
 if failed:raise RuntimeError('Retries exhausted for '+name+': '+str(failed))
 pending=[i for i in range(total) if i not in done and i not in running];pending.sort(key=lambda i:(not bool(attempts[i]),i));r=submit(script,pending)
 if r:subs.append(r);atomic(HERE/'STATE.json',state)
 return len(done)==total

def step(state):
 active={r[0] for r in queue()};smoke=read(HERE/'SMOKE_INPUTS.jsonl');folder=HERE/'smoke/q35_4b'
 if not all((folder/stem(r)).exists() for r in smoke):
  if state['smoke_job']+'_0' not in active:
   history=subprocess.check_output(['sacct','-n','-P','-j',state['smoke_job'],'-o','JobID,State,ExitCode'],text=True)
   terminal=[l for l in history.splitlines() if l.startswith(state['smoke_job']+'_0|')]
   if terminal and any(k in terminal[0] for k in ['FAILED','CANCELLED','TIMEOUT','COMPLETED','OUT_OF_MEMORY']):raise RuntimeError('Smoke failed: '+terminal[0])
  state['phase']='smoke';return False
 for r in smoke:
  value=json.loads((folder/stem(r)).read_text());assert value['complete'] and set(value['modes'])==set(METHODS)
  for method,v in value['modes'].items():assert len(v['trace'])==dict(visual_rag=1,text_rag=1,visdom=3,dr_v=5,dr_vt=6)[method]
 if not (HERE/'SMOKE_PASS.json').exists():atomic(HERE/'SMOKE_PASS.json',dict(passed=True,questions=5,methods=METHODS,job=state['smoke_job'],unix=time.time()))
 rows=read(HERE/'INPUTS.jsonl');outputs={p.name for p in (HERE/'full/q35_4b').glob('*.json')};done={i for i in range(48) if all(stem(r) in outputs for j,r in enumerate(rows) if (j%384)//8==i)}
 finished=stage(state,'full',48,done,active,'full.sbatch');state.update(phase='full_generation',questions=len(outputs),method_answers=5*len(outputs))
 if finished:
  from systems.b336_qwen35_4b_baselines.grade import prepare
  if not (HERE/'teacher/PREPARATION.json').exists():prepare()
  done={i for i in range(GRADE_SHARDS) if (HERE/'teacher'/('COMPLETE_'+str(i)+'.json')).exists()};finished=stage(state,'grade',GRADE_SHARDS,done,active,'grade.sbatch');state.update(phase='complete' if finished else 'offline_grading',grade_shards_complete=len(done))
  return finished
 return False

def main():
 from systems.b336_qwen35_4b_baselines.report import main as report
 with (HERE/'WORKFLOW.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   state=json.loads((HERE/'STATE.json').read_text())
   try:finished=step(state)
   except Exception:
    error=traceback.format_exc();print(error,flush=True)
    if 'Smoke failed' in error or 'Retries exhausted' in error:state.update(phase='needs_repair',error=error);atomic(HERE/'STATE.json',state);report(state);raise
    finished=False
   state['unix']=time.time();atomic(HERE/'STATE.json',state);report(state)
   if finished:return
   time.sleep(20)
if __name__=='__main__':main()
