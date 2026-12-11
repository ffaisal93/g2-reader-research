import fcntl,subprocess,time,traceback,os,socket
from systems.b349_updated_refine_suite.common import *
def queue():
 raw=subprocess.check_output(['squeue','-h','-r','-u','faisalf','-o','%i|%T|%b|%P|%D'],text=True)
 return [line.split('|') for line in raw.splitlines() if line.strip()]
CPU={'checker_postfit','policy_fit'}
def tasks():
 out=[dict(phase='source_teacher',family=f,batch=b,batches=4) for f in NEW for b in range(4)]
 for f in NEW:
  out.append(dict(phase='train',family=f,batch=0,batches=1))
  out.extend(dict(phase='features',family=f,batch=b,batches=4) for b in range(4))
  out.append(dict(phase='checker_postfit',family=f,batch=0,batches=1))
 for f in MODELS:
  out.append(dict(phase='policy_fit',family=f,batch=0,batches=1))
  out.append(dict(phase='smoke',family=f,batch=0,batches=1))
  batches=48 if f=='q3vl_32b' else 24
  out.extend(dict(phase='full',family=f,batch=b,batches=batches) for b in range(batches))
  n=8 if f=='q3vl_32b' else 4
  out.extend(dict(phase='timing',family=f,batch=b,batches=n) for b in range(n))
 out.extend(dict(phase='grade',family='q3',batch=b,batches=8) for b in range(8))
 for i,t in enumerate(out):
  t['id']=i;p=HERE/'tasks'/(str(i)+'.json')
  if p.exists():assert json.loads(p.read_text())==t
  else:atomic(p,t)
 return out
def assigned(t):
 f=t['family'];tp=MODELS[f]['tp'];workers=8//(2*tp if t['phase'] in ['smoke','full','timing'] else tp)
 if t['phase']=='features':rows=inputs(f)
 elif t['phase']=='smoke':return read(HERE/'SMOKE_INPUTS.jsonl')
 elif t['phase']=='timing':rows=read(HERE/'TIMING_INPUTS.jsonl')
 else:rows=benchmark_rows()
 return [r for w in range(workers) for r in rows[t['batch']*workers+w::t['batches']*workers]]
def finished(t):
 p=t['phase'];f=t['family'];b=t['batch']
 if p=='source_teacher':return (HERE/'source_teacher'/f/('COMPLETE_'+str(b)+'.json')).exists()
 if p=='train':return (HERE/'training'/f/'TRAINING_COMPLETE.json').exists()
 if p=='checker_postfit':return (HERE/'frozen'/(f+'_FROZEN.json')).exists()
 if p=='policy_fit':return (HERE/'frozen'/(f+'_POLICY_FROZEN.json')).exists()
 if p=='grade':return (HERE/'benchmark_teacher'/('COMPLETE_'+str(b)+'.json')).exists()
 category={'features':'features','smoke':'smoke','full':'benchmark','timing':'timing'}[p]
 return all((HERE/category/f/stem(r)).exists() for r in assigned(t))
def ready(t,definitions,done):
 p=t['phase'];f=t['family']
 def all_done(phase,family):return all(q['id'] in done for q in definitions if q['phase']==phase and (family is None or q['family']==family))
 if p=='source_teacher':return True
 if p=='train':return all_done('source_teacher',f)
 if p=='features':return all_done('train',f)
 if p=='checker_postfit':return all_done('features',f)
 if p=='policy_fit':return (HERE/'POLICY_IMPLEMENTATION_READY.json').exists() and ((f in REUSED) or all_done('checker_postfit',f))
 if p=='smoke':return (HERE/'SERVING_IMPLEMENTATION_READY.json').exists() and all_done('policy_fit',f)
 if p=='timing' and f=='q3vl_32b' and (HERE/'POST_POOL_PLAN.json').exists() and json.loads((HERE/'POST_POOL_PLAN.json').read_text()).get('enabled'):return False
 if p in ['full','timing']:return all_done('smoke',f)
 if p=='grade':return all_done('full',None)
 return False
def main():
 definitions=tasks()
 with (HERE/'WORKFLOW.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  atomic(HERE/'CONTROLLER.json',dict(pid=os.getpid(),host=socket.gethostname(),unix=time.time()))
  while True:
   state=json.loads((HERE/'STATE.json').read_text())
   try:
    done=set(state.get('done_ids',[]))|{t['id'] for t in definitions if finished(t)}
    queued=queue()
    cancel_pending={s['job']+'_'+str(i) for s in state['submissions'] for i in s['ids'] if i in done}
    cancel_pending={r[0] for r in queued if r[0] in cancel_pending and r[1]=='PENDING'}
    if cancel_pending:subprocess.run(['scancel',*sorted(cancel_pending)],check=True)
    active={r[0] for r in queued if r[0] not in cancel_pending};running={i for s in state['submissions'] for i in s['ids'] if s['job']+'_'+str(i) in active}
    attempts={i:sum(i in s['ids'] for s in state['submissions']) for i in range(len(definitions))}
    limits={i:(20 if definitions[i]['phase']=='train' and definitions[i]['family']=='q3vl_32b' and json.loads((HERE/'training/q3vl_32b/PROGRESS.json').read_text()).get('step',0)>16 else 10) for i in attempts}
    assert not any(attempts[i]>=limits[i] for i in attempts if i not in done|running),'Retry limit'
    ids=[t['id'] for t in definitions if t['id'] not in done|running and ready(t,definitions,done)]
    priority={'source_teacher':0,'train':1,'features':2,'checker_postfit':3,'policy_fit':4,'smoke':5,'timing':6,'full':7,'grade':8}
    ids.sort(key=lambda i:(priority[definitions[i]['phase']],not bool(attempts[i]),i))
    for cpu in [False,True]:
     pending=[i for i in ids if (definitions[i]['phase'] in CPU)==cpu]
     if not pending:continue
     with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as submit_lock:
      fcntl.flock(submit_lock,fcntl.LOCK_EX)
      current=[r for r in queue() if ('gpu' not in r[2].lower())==cpu]
      capacity=max(0,25-(len(current) if cpu else sum(int(r[4]) for r in current)))
      pending=pending[:capacity]
      if not pending:continue
      options=[]
      if not cpu and 24 in pending:
       if capacity<4:continue
       pending=[24];options=['--nodes=4','--ntasks=8','--ntasks-per-node=2','--cpus-per-task=28']
      if not cpu:
       if not any('extended' in r[3].split(',') for r in current) and not ((HERE/'POST_POOL_PLAN.json').exists() and all(t['id'] in done for t in definitions if t['phase']=='full')):options+=['--partition=extended'];pending=pending[:1]
       minutes=max({'source_teacher':45,'train':90,'features':30,'smoke':30,'full':45,'timing':45,'grade':45}[definitions[i]['phase']] for i in pending)
       minimum='00:30:00' if any(definitions[i]['family']=='q3vl_32b' and definitions[i]['phase'] in ['full','timing'] for i in pending) else '00:20:00'
       options+=['--time='+str(minutes),'--time-min='+minimum]
      for i in pending:
       if definitions[i]['phase']=='train':
        from systems.b349_updated_refine_suite.teacher import training_rows
        training_rows(definitions[i]['family'])
      out=subprocess.run(['sbatch','--parsable',*options,'--array='+','.join(map(str,pending)),str(HERE/'frontier'/('cpu.sbatch' if cpu else 'batch.sbatch'))],capture_output=True,text=True)
      assert out.returncode==0,out.stderr
      state['submissions'].append(dict(job=out.stdout.strip().split(';')[0],ids=pending,cpu=cpu,unix=time.time()));atomic(HERE/'STATE.json',state)
    state.update(phase='running_updated_suite',done_ids=sorted(done),completed_tasks=len(done),total_tasks=len(definitions),unix=time.time());atomic(HERE/'STATE.json',state)
    if len(done)==len(definitions):
     from systems.b349_updated_refine_suite.report import main as report,audit
     audit();state['phase']='complete';atomic(HERE/'STATE.json',state);report(state);return
   except Exception:
    error=traceback.format_exc();print(error,flush=True);state['last_error']=error;atomic(HERE/'STATE.json',state)
    if 'Retry limit' in error:raise
   time.sleep(20)
if __name__=='__main__':main()
