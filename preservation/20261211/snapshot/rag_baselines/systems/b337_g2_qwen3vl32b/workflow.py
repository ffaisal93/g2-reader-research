"""Smoke-gated resumable 4B graph/QA/grading workflow, <=25 GPU jobs globally."""
import fcntl,hashlib,json,os,subprocess,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/'experiments/b337_g2_qwen3vl32b';FAMILY='q3vl_32b';GRADE_SHARDS=8

def read(path):return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
def atomic(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)
def qstem(row):return hashlib.sha256(row['id'].encode()).hexdigest()+'.json'
def dstem(row):return hashlib.sha256((row['dataset']+'::'+row['document']).encode()).hexdigest()+'.json'
def queue():
 raw=subprocess.check_output(['squeue','-h','-r','-u','faisalf','-o','%i|%T|%b|%P'],text=True)
 return [l.split('|') for l in raw.splitlines() if l.strip()]
def record_error(kind,**data):
 with (HERE/'ERRORS.jsonl').open('a') as f:f.write(json.dumps(dict(kind=kind,unix=time.time(),**data))+'\n')
def submit(script,indices):
 with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);current=[r for r in queue() if 'gpu' in r[2].lower()];indices=indices[:max(0,25-len(current))]
  if not indices:return None
  options=[]
  if not any('extended' in r[3].split(',') for r in current):options=['--partition=extended'];indices=indices[:1]
  command=['sbatch','--parsable',*options,'--array='+','.join(map(str,indices)),str(HERE/'frontier'/script)]
  result=subprocess.run(command,text=True,capture_output=True)
  if result.returncode:record_error('submission',script=script,stderr=result.stderr);return None
  return dict(job=result.stdout.strip().split(';')[0],indices=indices,unix=time.time())
def stage(state,name,total,done,ready,active,script):
 submissions=state.setdefault(name+'_submissions',[])
 running={i for s in submissions for i in s['indices'] if s['job']+'_'+str(i) in active}
 attempts={i:sum(i in s['indices'] for s in submissions) for i in range(total)}
 failed=[i for i in range(total) if i in ready and i not in done and i not in running and attempts[i]>=8]
 if failed:raise RuntimeError(name+' exhausted retries: '+str(failed))
 pending=[i for i in range(total) if i in ready and i not in done and i not in running]
 pending.sort(key=lambda i:(not bool(attempts[i]),attempts[i],i))
 result=submit(script,pending)
 if result:submissions.append(result);atomic(HERE/'STATE.json',state)
 return len(done)==total

def report(state):
 from systems.b337_g2_qwen3vl32b.report import main
 main(state)

def step(state):
 queued=queue();active={r[0] for r in queued}
 if not (HERE/'MODEL_READY.json').exists():
  if state.get('download_pid'):
   if not Path('/proc/'+str(state['download_pid'])).exists():raise RuntimeError('Smoke did not pass: checkpoint download stopped without MODEL_READY')
   state.update(phase='model_download',unix=time.time());atomic(HERE/'STATE.json',state);report(state);return False
  history=subprocess.check_output(['sacct','-n','-P','-j',state['download_job'],'-o','JobID,State,ExitCode'],text=True)
  terminal=[l for l in history.splitlines() if l.startswith(state['download_job']+'|')]
  if terminal and any(k in terminal[0] for k in ['FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','COMPLETED']):raise RuntimeError('Smoke did not pass: model download failed '+terminal[0])
  state.update(phase='model_download',unix=time.time());atomic(HERE/'STATE.json',state);report(state);return False
 if not state.get('smoke_job'):
  result=submit('smoke.sbatch',[0])
  if result:state['smoke_job']=result['job']
  state.update(phase='smoke_queued' if result else 'waiting_gpu_slot',unix=time.time());atomic(HERE/'STATE.json',state);report(state);return False
 if not (HERE/'SMOKE_PASS.json').exists():
  if state['smoke_job']+'_0' not in active:
   # squeue may briefly omit a just-submitted task; accounting decides terminal state.
   history=subprocess.check_output(['sacct','-n','-P','-j',state['smoke_job'],'-o','JobID,State,ExitCode'],text=True)
   terminal=[l for l in history.splitlines() if l.startswith(state['smoke_job']+'_0|')]
   if terminal and any(k in terminal[0] for k in ['FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','COMPLETED']):raise RuntimeError('Smoke did not pass: '+terminal[0])
  state.update(phase='end_to_end_smoke',unix=time.time());atomic(HERE/'STATE.json',state);report(state);return False
 state['smoke_passed']=True
 files={p.name for p in (HERE/'graphs'/FAMILY).glob('*.json')}
 bins=json.loads((HERE/'GRAPH_SHARDS.json').read_text());graph_done={i for i in range(48) if all(dstem(d) in files for w in range(4) for d in bins[4*i+w])}
 stage(state,'graphs',48,graph_done,set(range(48)),active,'graphs.sbatch')
 rows=read(HERE/'INPUTS.jsonl');outputs={p.name for p in (HERE/'full'/FAMILY).glob('*.json')}
 batches=[[r for j,r in enumerate(rows) if (j%192)//4==i] for i in range(48)]
 qa_done={i for i,batch in enumerate(batches) if all(qstem(r) in outputs for r in batch)}
 qa_ready={i for i,batch in enumerate(batches) if all(all(dstem(dict(dataset=r['dataset'],document=d)) in files for d in r['allowed_documents']) for r in batch)}
 done=stage(state,'full',48,qa_done,qa_ready,active,'full.sbatch')
 state.update(phase='full_qa_generation' if state.get('full_submissions') else 'graph_construction',graphs=len(files),qa=len(outputs),unix=time.time())
 if done:
  from systems.b337_g2_qwen3vl32b.grade import prepare
  if not (HERE/'teacher/PREPARATION.json').exists():prepare()
  grades={i for i in range(GRADE_SHARDS) if (HERE/'teacher'/('COMPLETE_'+str(i)+'.json')).exists()}
  finished=stage(state,'grade',GRADE_SHARDS,grades,set(range(GRADE_SHARDS)),active,'grade.sbatch');state['phase']='complete' if finished else 'offline_grading';state['grade_shards_complete']=len(grades)
  atomic(HERE/'STATE.json',state);report(state)
  if finished:
   from systems.b337_g2_qwen3vl32b.audit import main
   main();return True
 atomic(HERE/'STATE.json',state);report(state);return False

def main():
 with (HERE/'WORKFLOW.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   state=json.loads((HERE/'STATE.json').read_text())
   try:
    if step(state):return
   except RuntimeError as error:
    if 'Smoke did not pass' in str(error) or 'exhausted retries' in str(error):
     state.update(phase='needs_repair',error=str(error),unix=time.time());atomic(HERE/'STATE.json',state);report(state);raise
    record_error('controller',error=traceback.format_exc())
   except Exception:record_error('controller',error=traceback.format_exc())
   time.sleep(20)
if __name__=='__main__':main()
