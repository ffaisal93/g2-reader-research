"""Small reference-blind screen, then deduplicated offline grading."""
import fcntl,os,subprocess,time,traceback
from systems.b344_check_refine_candidate_pilot.common import *
from systems.b337_g2_qwen3vl32b.workflow import queue

def tasks():
 out=[]
 for family in MODELS:
  out.append(dict(phase='smoke',family=family,batch=0))
  out.extend(dict(phase='screen',family=family,batch=i) for i in range(BATCHES))
 out.extend(dict(phase='grade',family='q3',batch=i) for i in range(2))
 for i,t in enumerate(out):t['id']=i;atomic(HERE/'tasks'/(str(i)+'.json'),t)
 return out

def assigned(t):
 if t['phase']=='grade':return []
 return read(HERE/'SMOKE_INPUTS.jsonl') if t['phase']=='smoke' else [r for w in range(4) for r in read(HERE/'INPUTS.jsonl')[t['batch']*4+w::BATCHES*4]]

def finished(t):
 if t['phase']=='grade':return (HERE/'teacher'/('COMPLETE_'+str(t['batch'])+'.json')).exists()
 for r in assigned(t):
  path=HERE/'full'/t['family']/stem(r)
  if not path.exists():return False
  record=json.loads(path.read_text());assert record['complete'] and record['reference_blind'] and not record['checker_retrained']
  if t['phase']=='smoke':
   parity=record['current_reference_parity']
   assert parity is not None and all(parity.values()),'Current-method reproduction failed: '+str((t['family'],r['id'],parity))
 return True

def ready(t,alltasks,done):
 if t['phase']=='smoke':return True
 if t['phase']=='screen':return all(x['id'] in done for x in alltasks if x['phase']=='smoke' and x['family']==t['family'])
 return all(x['id'] in done for x in alltasks if x['phase']=='screen')

def submit(state,ids):
 with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);current=[r for r in queue() if 'gpu' in r[2].lower()];ids=ids[:max(0,25-len(current))]
  if not ids:return
  opts=[]
  if not any('extended' in r[3].split(',') for r in current):opts=['--partition=extended'];ids=ids[:1]
  out=subprocess.run(['sbatch','--parsable',*opts,'--array='+','.join(map(str,ids)),str(HERE/'frontier/batch.sbatch')],capture_output=True,text=True)
  if out.returncode:raise RuntimeError(out.stderr)
  state.setdefault('submissions',[]).append(dict(job=out.stdout.strip().split(';')[0],ids=ids,unix=time.time()));atomic(HERE/'STATE.json',state)

def main():
 from systems.b344_check_refine_candidate_pilot.report import main as report
 definitions=tasks()
 with (HERE/'WORKFLOW.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   state=json.loads((HERE/'STATE.json').read_text())
   try:
    done={t['id'] for t in definitions if finished(t)};active={r[0] for r in queue()}
    running={i for s in state.get('submissions',[]) for i in s['ids'] if s['job']+'_'+str(i) in active}
    attempts={i:sum(i in s['ids'] for s in state.get('submissions',[])) for i in range(len(definitions))}
    failed=[i for i in attempts if attempts[i]>=6 and i not in done|running]
    if failed:raise RuntimeError('Retry limit: '+str(failed))
    eligible=[t['id'] for t in definitions if t['id'] not in done|running and ready(t,definitions,done)]
    eligible.sort(key=lambda i:(definitions[i]['phase']!='smoke',attempts[i]==0,i));submit(state,eligible)
    state.update(phase='grading' if all(t['id'] in done for t in definitions if t['phase']=='screen') else 'candidate_screen',completed_tasks=len(done),total_tasks=len(definitions),answers={f:len(list((HERE/'full'/f).glob('*.json'))) for f in MODELS},unix=time.time())
    atomic(HERE/'STATE.json',state);complete=report(state)
    if complete:
     state.update(phase='complete',unix=time.time());atomic(HERE/'STATE.json',state);report(state)
     atomic(HERE/'FINAL_AUDIT.json',dict(complete=True,questions_per_model=64,variants=list(VARIANTS),frozen_checker_diagnostic_only=True,reference_blind_generation=True,all_answers_scored=True,unix=time.time()))
     atomic(HERE/'PRIORITY_REQUEST.json',dict(active=False,complete=True));return
   except Exception:
    error=traceback.format_exc();print(error,flush=True);state.update(last_error=error,unix=time.time());atomic(HERE/'STATE.json',state)
    if 'reproduction failed' in error or 'Retry limit' in error:raise
   time.sleep(10)
if __name__=='__main__':main()
