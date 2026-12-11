"""Checkpointed Slurm workflow; all submissions count toward25 GPU nodes."""
import fcntl,subprocess,traceback,socket
from systems.b357_original_matched.common import *

def definitions():
 out=[]
 for f in ['q35_4b','q3vl_32b']:
  out.append(dict(phase='generation_smoke',family=f,nodes=1))
 for f in ['q35_4b','q3vl_32b']:
  out.extend(dict(phase=p,family=f,nodes=11 if f=='q3vl_32b' else 1) for p in ['critic_generate','policy_generate'])
 for f in ['q35_4b','q3vl_32b']:
  out.extend(dict(phase='teacher',family=f,nodes=1,batch=b,batches=4) for b in range(4))
  out.append(dict(phase='data',family=f,nodes=0))
  out.append(dict(phase='train',family=f,nodes=4 if f=='q3vl_32b' else 1))
  out.append(dict(phase='features',family=f,nodes=4 if f=='q3vl_32b' else 1))
  out.append(dict(phase='postfit',family=f,nodes=0))
  out.append(dict(phase='smoke',family=f,nodes=1))
  out.append(dict(phase='full',family=f,nodes=8))
  out.extend(dict(phase='grade',family=f,nodes=1,batch=b,batches=4) for b in range(4))
 for i,t in enumerate(out):
  t['id']=i;p=BASE/'tasks'/(str(i)+'.json')
  if p.exists():assert json.loads(p.read_text())==t
  else:atomic(p,t)
 return out

def good(paths):
 for p in paths:
  if not p.exists():return False
  if not json.loads(p.read_text()).get('complete'):return False
 return True

def done(t):
 f=t['family'];p=BASE/f;phase=t['phase']
 if phase=='generation_smoke':
  n=2 if f=='q3vl_32b' else 8
  rr=sorted(critic_rows(),key=lambda r:-(2000*len(r['candidate_pages'])+sum(len(c['text']) for c in r['policy_chunks'])))[:n]
  return good([p/'critic'/stem(r) for r in rr])
 if phase in ['critic_generate','policy_generate']:
  rr=critic_rows() if phase=='critic_generate' else policy_rows();cat='critic' if phase=='critic_generate' else 'policy'
  return good([p/cat/stem(r) for r in rr])
 if phase=='teacher':return (p/'source_teacher'/('COMPLETE_'+str(t['batch'])+'.json')).exists()
 if phase=='data':return (p/'LABEL_AUDIT.json').exists()
 if phase=='train':return (p/'training'/f/'TRAINING_COMPLETE.json').exists()
 if phase=='features':return all((p/'features'/stem(r)).exists() for r in critic_rows()) and all((p/'policy_features'/stem(r)).exists() for r in policy_rows())
 if phase=='postfit':return (p/'FROZEN.json').exists() or (p/'NO_SOURCE_POLICY.json').exists()
 if (p/'NO_SOURCE_POLICY.json').exists():return True
 if phase=='smoke':return good([p/'smoke'/f/stem(r) for r in read(BASE/'SMOKE_INPUTS.jsonl')]) and (p/'technical/PARITY.json').exists()
 if phase=='full':return good([p/'full'/f/stem(r) for r in read(BASE/'INPUTS.jsonl')]) and good([p/'timing'/f/stem(r) for r in read(BASE/'TIMING_INPUTS.jsonl')])
 if phase=='grade':return (p/'teacher'/('BENCHMARK_COMPLETE_'+str(t['batch'])+'.json')).exists()
 raise ValueError(t)

def ready(t,tasks,completed):
 f=t['family'];phase=t['phase']
 def all_done(p):return all(q['id'] in completed for q in tasks if q['family']==f and q['phase']==p)
 if phase=='generation_smoke':return True
 if phase in ['critic_generate','policy_generate']:return all_done('generation_smoke')
 if phase=='teacher':return all_done('critic_generate') and all_done('policy_generate')
 if phase=='data':return all_done('teacher')
 if phase=='train':return all_done('data')
 if phase=='features':return all_done('train')
 if phase=='postfit':return all_done('features')
 if phase=='smoke':return all_done('postfit')
 if phase=='full':return all_done('smoke')
 if phase=='grade':return all_done('full')
 return False

def queue():
 raw=subprocess.check_output(['squeue','-h','-r','-u','faisalf','-o','%i|%T|%P|%D'],text=True)
 return [line.split('|') for line in raw.splitlines() if line.strip()]

def report(state,final=False):
 models={};lines=['# Original-method matched replication: Qwen3.5-4B and Qwen3-VL-32B','',
  'Original checker inputs, BM25@5 policy data, prompts, source-label validation/repair, training recipe, '
  'readout fitting, CUDA-event cost unit and calibration rules are preserved. See MATCH_AUDIT.json. '
  'The 32B model needs vertical memory sharding, with the same eight training replicas and global batch size of 8.', '',
  '| Model | Critic generation | Policy generation | Training | Benchmark | Status |','|---|---:|---:|---|---:|---|']
 for f in ['q35_4b','q3vl_32b']:
  p=BASE/f
  def count(cat):return sum(json.loads(q.read_text()).get('complete',False) for q in (p/cat).glob('*.json'))
  progress=p/'training'/f/'PROGRESS.json';train=str(json.loads(progress.read_text())) if progress.exists() else 'pending'
  status='running'
  if (p/'NO_SOURCE_POLICY.json').exists():status='Original source-calibration requirements not met'
  if final:
   env=os.environ.copy();env['MATCH_FAMILY']=f
   value=subprocess.run([str(ROOT.parent/'multilingual_uncertainty/.venv/bin/python'),'-B','-m','systems.b357_original_matched.finalize'],env=env,capture_output=True,text=True)
   assert value.returncode==0,value.stderr
   models[f]=json.loads((p/'FINAL_RESULTS.json').read_text());status='complete'
  lines.append('| '+MODELS[f]['name']+f" | {count('critic')}/432 | {count('policy')}/368 | {train} | {count('full/'+f)}/2271 | {status} |")
 if final:
  atomic(BASE/'RESULTS.json',dict(complete=True,models=models,original_method_match_audit_sha256=sha(BASE/'MATCH_AUDIT.json')))
 (BASE/'REPORT.md').write_text('\n'.join(lines)+'\n')

def main():
 (BASE/'tasks').mkdir(exist_ok=True)
 tasks=definitions();py=ROOT.parent/'multilingual_uncertainty/.venv/bin/python'
 with (BASE/'WORKFLOW.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  atomic(BASE/'CONTROLLER.json',dict(pid=os.getpid(),host=socket.gethostname(),slurm_job=os.environ.get('SLURM_JOB_ID'),unix=time.time()))
  start=time.time()
  while True:
   state=json.loads((BASE/'STATE.json').read_text())
   try:
    completed={t['id'] for t in tasks if done(t)};q=queue();active={r[0] for r in q}
    running={i for s in state['submissions'] if s['job']+'_'+str(s['array']) in active for i in s['ids']}
    candidates=[t for t in tasks if t['id'] not in completed|running and ready(t,tasks,completed)]
    priority={'generation_smoke':0,'critic_generate':1,'policy_generate':1,'teacher':2,'data':3,'train':4,'features':5,'postfit':6,'smoke':7,'full':8,'grade':9}
    candidates.sort(key=lambda t:(priority[t['phase']],t['id']))
    for t in [t for t in candidates if not t['nodes']]:
     env=os.environ.copy();env['MATCH_FAMILY']=t['family']
     module='systems.b357_original_matched.teacher' if t['phase']=='data' else 'systems.b357_original_matched.postfit'
     script='from '+module+' import '+('data' if t['phase']=='data' else 'main')+'; '+('data' if t['phase']=='data' else 'main')+'()'
     result=subprocess.run([str(py),'-u','-B','-c',script],env=env,capture_output=True,text=True)
     (BASE/'logs'/('cpu_'+str(t['id'])+'.out')).write_text(result.stdout)
     (BASE/'logs'/('cpu_'+str(t['id'])+'.err')).write_text(result.stderr)
     assert result.returncode==0,result.stderr
    gpu=[t for t in candidates if t['nodes']]
    own_active=any(s['job']+'_'+str(s['array']) in active for s in state['submissions'])
    if gpu and not own_active:
     with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as submit_lock:
      fcntl.flock(submit_lock,fcntl.LOCK_EX);current=queue();used=sum(int(r[3]) for r in current if r[2]!='service')
      chosen=[];nodes=0
      for t in gpu:
       attempts=sum(t['id'] in s['ids'] for s in state['submissions']);assert attempts<8,('Retry limit',t)
       if used+nodes+t['nodes']<=25:chosen.append(t);nodes+=t['nodes']
      if chosen:
       minutes=120 if any(t['phase'] in ['train','critic_generate','policy_generate','features','full'] for t in chosen) else 60
       minimum=5 if all(t['phase']=='generation_smoke' for t in chosen) else 20
       ids=[t['id'] for t in chosen];array=ids[0]
       cmd=['sbatch','--parsable','--partition=extended','--export=ALL,MATCH_POOL='+':'.join(map(str,ids)),
        '--nodes='+str(nodes),'--ntasks='+str(nodes),'--ntasks-per-node=1','--cpus-per-task=56',
        '--time='+str(minutes),'--time-min='+str(minimum),'--array='+str(array),str(BASE/'frontier/gpu.sbatch')]
       job=subprocess.check_output(cmd,text=True).strip().split(';')[0]
       state['submissions'].append(dict(ids=ids,array=array,job=job,nodes=nodes,unix=time.time()));atomic(BASE/'STATE.json',state)
    completed={t['id'] for t in tasks if done(t)}
    state.update(phase='running',done_ids=sorted(completed),completed_tasks=len(completed),total_tasks=len(tasks),unix=time.time())
    atomic(BASE/'STATE.json',state);report(state)
    if len(completed)==len(tasks):
     report(state,final=True);state['phase']='complete';atomic(BASE/'STATE.json',state);return
    if time.time()-start>6000:
     cmd=['sbatch','--parsable','--dependency=afterany:'+os.environ['SLURM_JOB_ID'],str(BASE/'frontier/controller.sbatch')]
     job=subprocess.check_output(cmd,text=True).strip().split(';')[0];atomic(BASE/'NEXT_CONTROLLER.json',dict(job=job,after=os.environ['SLURM_JOB_ID']));return
   except Exception:
    state['last_error']=traceback.format_exc();print(state['last_error'],flush=True);atomic(BASE/'STATE.json',state)
    if 'Retry limit' in state['last_error']:raise
   time.sleep(20)
if __name__=='__main__':main()
