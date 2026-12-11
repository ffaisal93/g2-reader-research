import fcntl,subprocess,time,traceback
from functools import lru_cache
from systems.b345_candidate_checker_retraining.common import *
from systems.b337_g2_qwen3vl32b.workflow import queue

@lru_cache(maxsize=None)
def input_rows(filename):return read(HERE/filename)

def tasks():
 out=[dict(phase='source_teacher',family=f,batch=b) for f in BASE_MODELS for b in range(4)]
 for key in MODELS:
  out.append(dict(phase='train',family=key,batch=0))
  out.extend(dict(phase='features',family=key,batch=b) for b in range(4))
  out.append(dict(phase='postfit',family=key,batch=0));out.append(dict(phase='smoke',family=key,batch=0));out.extend(dict(phase='screen',family=key,batch=b) for b in range(4))
 out.extend(dict(phase='grade',family='q3',batch=b) for b in range(2))
 for i,t in enumerate(out):t['id']=i;atomic(HERE/'tasks'/(str(i)+'.json'),t)
 return out

def finished(t):
 phase=t['phase'];f=t['family'];b=t['batch']
 if phase=='source_teacher':return (HERE/'source_teacher'/f/('COMPLETE_'+str(b)+'.json')).exists()
 if phase=='train':return (HERE/'training'/f/'TRAINING_COMPLETE.json').exists()
 if phase=='postfit':return (HERE/'frozen'/(f+'_FROZEN.json')).exists()
 if phase=='grade':return (HERE/'teacher'/('COMPLETE_'+str(b)+'.json')).exists()
 if phase=='features':return all((HERE/'features'/f/stem(r)).exists() for w in range(8) for r in input_rows('DEVELOPMENT_INPUTS.jsonl')[b*8+w::32])
 rows=input_rows('INPUTS.jsonl')[:4] if phase=='smoke' else [r for w in range(4) for r in input_rows('INPUTS.jsonl')[b*4+w::16]]
 return all((HERE/'variant_runs'/variant(f)/'full'/base_family(f)/stem(r)).exists() for r in rows)

def ready(t,definitions,done):
 phase=t['phase'];f=t['family']
 def all_done(p,family):return all(x['id'] in done for x in definitions if x['phase']==p and x['family']==family)
 if phase=='source_teacher':return True
 if phase=='train':return all_done('source_teacher',base_family(f))
 if phase=='features':return all_done('train',f)
 if phase=='postfit':return all_done('features',f)
 if phase=='smoke':return all_done('postfit',f)
 if phase=='screen':return all_done('smoke',f)
 return all(x['id'] in done for x in definitions if x['phase']=='screen')

def submit(state,ids,definitions,cpu):
 with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);current=[r for r in queue() if ('gpu' not in r[2].lower())==cpu];ids=ids[:max(0,25-len(current))]
  if not ids:return
  options=[]
  if not cpu and not any('extended' in r[3].split(',') for r in current):options=['--partition=extended'];ids=ids[:1]
  if not cpu:
   limits=dict(source_teacher=45,train=60,features=30,smoke=30,screen=30,grade=45)
   minutes=max(limits[definitions[i]['phase']] for i in ids);options+=['--time='+str(minutes),'--time-min=00:15:00']
  for i in ids:
   if definitions[i]['phase']=='train':
    from systems.b345_candidate_checker_retraining.teacher import training_rows
    training_rows(definitions[i]['family'])
  out=subprocess.run(['sbatch','--parsable',*options,'--array='+','.join(map(str,ids)),str(HERE/'frontier'/('cpu.sbatch' if cpu else 'batch.sbatch'))],capture_output=True,text=True)
  if out.returncode:raise RuntimeError(out.stderr)
  state.setdefault('submissions',[]).append(dict(job=out.stdout.strip().split(';')[0],ids=ids,cpu=cpu,unix=time.time()));atomic(HERE/'STATE.json',state)

def main():
 from systems.b345_candidate_checker_retraining.report import main as report
 definitions=tasks()
 with (HERE/'WORKFLOW.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   state=json.loads((HERE/'STATE.json').read_text())
   try:
    cached=set(state.get('done_ids',[]));done=cached|{t['id'] for t in definitions if t['id'] not in cached and finished(t)};state['done_ids']=sorted(done)
    active={r[0] for r in queue()};running={i for s in state.get('submissions',[]) for i in s['ids'] if s['job']+'_'+str(i) in active}
    attempts={i:sum(i in s['ids'] for s in state.get('submissions',[])) for i in range(len(definitions))}
    bad=[i for i in attempts if attempts[i]>=8 and i not in done|running]
    if bad:raise RuntimeError('Retry limit: '+str(bad))
    eligible=[t['id'] for t in definitions if t['id'] not in done|running and ready(t,definitions,done)]
    priority=dict(source_teacher=0,train=1,features=2,postfit=3,smoke=4,screen=5,grade=6);eligible.sort(key=lambda i:(priority[definitions[i]['phase']],not bool(attempts[i]),i))
    for cpu in [False,True]:submit(state,[i for i in eligible if (definitions[i]['phase']=='postfit')==cpu],definitions,cpu)
    state.update(phase='training_and_screening',completed_tasks=len(done),total_tasks=len(definitions),unix=time.time());atomic(HERE/'STATE.json',state)
    if time.time()-state.get('last_report_unix',0)>120 or len(done)==len(definitions):
     complete=report(state);state['last_report_unix']=time.time();atomic(HERE/'STATE.json',state)
     if complete and len(done)==len(definitions):
      from systems.b345_candidate_checker_retraining.audit import main as audit
      audit();state['phase']='complete';atomic(HERE/'STATE.json',state);report(state);return
   except Exception:
    error=traceback.format_exc();print(error,flush=True);state.update(last_error=error,unix=time.time());atomic(HERE/'STATE.json',state)
    if 'Retry limit' in error:raise
   time.sleep(20)
if __name__=='__main__':main()
