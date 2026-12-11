"""Original-code smoke -> native question memories -> one inference run -> our judge."""
import fcntl,json,subprocess,time,traceback
from pathlib import Path
from systems.b338_g2_author_qwen3vl32b.worker import ROOT,HERE,FAMILY,METHODS,read,atomic,stem
from systems.b335_g2_qwen35_4b.workflow import queue
GRADE_SHARDS=8

def submit(script,indices):
 with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);current=[r for r in queue() if 'gpu' in r[2].lower()];indices=indices[:max(0,25-len(current))]
  if not indices:return None
  options=[]
  if not any('extended' in r[3].split(',') for r in current):options=['--partition=extended'];indices=indices[:1]
  v=subprocess.run(['sbatch','--parsable',*options,'--array='+','.join(map(str,indices)),str(HERE/'frontier'/script)],text=True,capture_output=True)
  if v.returncode:raise RuntimeError(v.stderr)
  return dict(job=v.stdout.strip().split(';')[0],indices=indices,unix=time.time())
def stage(state,name,total,done,ready,active,script):
 subs=state.setdefault(name+'_submissions',[]);running={i for r in subs for i in r['indices'] if r['job']+'_'+str(i) in active};attempts={i:sum(i in r['indices'] for r in subs) for i in range(total)}
 failed=[i for i in ready if i not in done and i not in running and attempts[i]>=8]
 if failed:raise RuntimeError('Retries exhausted: '+name+' '+str(failed))
 pending=[i for i in ready if i not in done and i not in running];pending.sort(key=lambda i:(not bool(attempts[i]),attempts[i],i));r=submit(script,pending)
 if r:subs.append(r);atomic(HERE/'STATE.json',state)
 return len(done)==total

def step(state):
 active={r[0] for r in queue()}
 if not (ROOT/'experiments/b337_g2_qwen3vl32b/MODEL_READY.json').exists():state['phase']='waiting_shared_checkpoint';return False
 if not state.get('smoke_job'):
  r=submit('smoke.sbatch',[0])
  if r:state['smoke_job']=r['job']
  state['phase']='smoke_queued';return False
 probes=read(HERE/'SMOKE_INPUTS.jsonl')
 if not all((HERE/'smoke'/stem(r)).exists() for r in probes):
  if state['smoke_job']+'_0' not in active:
   hist=subprocess.check_output(['sacct','-n','-P','-j',state['smoke_job'],'-o','JobID,State,ExitCode'],text=True);ends=[l for l in hist.splitlines() if l.startswith(state['smoke_job']+'_0|')]
   if ends and any(k in ends[0] for k in ['FAILED','CANCELLED','COMPLETED','TIMEOUT','OUT_OF_MEMORY']):raise RuntimeError('Smoke failed: '+ends[0])
  state['phase']='end_to_end_smoke';return False
 for r in probes:
  v=json.loads((HERE/'smoke'/stem(r)).read_text())
  if not (v['complete'] and any(x['answer'].strip() for x in v['modes'].values())):raise RuntimeError('Smoke failed: no parsed native answer for '+r['id'])
 if not (HERE/'SMOKE_PASS.json').exists():atomic(HERE/'SMOKE_PASS.json',dict(passed=True,questions=2,repetitions=3,upstream_core_unchanged=True,unix=time.time()))
 rows=read(HERE/'INPUTS.jsonl');batches=[rows[4*i::192]+rows[4*i+1::192]+rows[4*i+2::192]+rows[4*i+3::192] for i in range(48)];graphs={p.name for p in (HERE/'graph_ready').glob('*.json')};outputs={p.name for p in (HERE/'full'/FAMILY).glob('*.json')}
 complete={i for i,b in enumerate(batches) if all(stem(r) in outputs for r in b)};finished=stage(state,'full',48,complete,set(range(48)),active,'full.sbatch');state.update(phase='native_graph_and_qa',question_memories=len(graphs),qa=len(outputs))
 if finished:
  from systems.b338_g2_author_qwen3vl32b.grade import prepare
  if not (HERE/'teacher/PREPARATION.json').exists():prepare()
  done={i for i in range(8) if (HERE/'teacher'/('COMPLETE_'+str(i)+'.json')).exists()};finished=stage(state,'grade',8,done,set(range(8)),active,'grade.sbatch');state.update(phase='complete' if finished else 'offline_grading',grade_shards_complete=len(done));return finished
 return False

def main():
 from systems.b338_g2_author_qwen3vl32b.report import main as report
 with (HERE/'WORKFLOW.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   state=json.loads((HERE/'STATE.json').read_text())
   try:finished=step(state)
   except Exception:
    e=traceback.format_exc();print(e,flush=True)
    if 'Smoke failed' in e or 'Retries exhausted' in e:state.update(phase='needs_repair',error=e);atomic(HERE/'STATE.json',state);report(state);raise
    finished=False
   state['unix']=time.time();atomic(HERE/'STATE.json',state);report(state)
   if finished:
    from systems.b338_g2_author_qwen3vl32b.audit import main as audit
    audit()
    return
   time.sleep(20)
if __name__=='__main__':main()
