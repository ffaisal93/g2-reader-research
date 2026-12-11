"""Finish the fixed role fit; use four eight-GPU nodes/family for read-only states."""
import argparse,fcntl,hashlib,json,os,subprocess
from systems.b309_all_expert_source_critic.data import HERE,FAMILIES
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
from systems.b292_trained_source_critic.workflow import queue

def main(exit_code=0):
 with (HERE/'WORKFLOW.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);p=HERE/'STATE.json';state=json.loads(p.read_text()) if p.exists() else dict(training=[],evaluation=[]);own=os.environ.get('SLURM_ARRAY_JOB_ID','')+'_'+os.environ.get('SLURM_ARRAY_TASK_ID','');active=queue();active.pop(own,None)
  if exit_code:state.update(phase='worker_error_requires_inspection',worker=own,exit_code=exit_code);atomic(p,state);return
  pending={'training':[],'evaluation':[]};summary={};allowed=HERE/'RESUME_ALLOWED_FAILURES.json';allowed=set(json.loads(allowed.read_text())['allowed_task_ids']) if allowed.exists() else set()
  def failure(key,task):
   for j in state[key]:
    uid=j+'_'+str(task)
    if uid in allowed:continue
    status=subprocess.check_output(['sacct','-X','-n','-j',uid,'--format=State','--parsable2'],text=True)
    if any(x in status for x in ['FAILED','OUT_OF_MEMORY','CANCELLED']):
     state.update(phase='accounting_failure_requires_inspection',worker=uid,accounting=status,summary=summary);atomic(p,state);return True
   return False
  for i,f in enumerate(FAMILIES):
   trained=(HERE/'training'/f/'TRAINING_COMPLETE.json').exists();rows=read(HERE/'inputs'/(f+'.jsonl'));missing=[k for k,r in enumerate(rows) if not (HERE/'features'/f/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists()];summary[f]=dict(trained=trained,features=len(rows)-len(missing),expected=len(rows))
   if trained and not missing:continue
   if any(j+'_'+str(i) in active for j in state['training']):continue
   if not trained:
    if failure('training',i):return
    pending['training'].append(i)
   else:
    for chunk in range(4):
     task=4*i+chunk
     if not any(k%32//8==chunk for k in missing):continue
     if any(j+'_'+str(task) in active for j in state['evaluation']):continue
     if failure('evaluation',task):return
     pending['evaluation'].append(task)
  for key,tasks in pending.items():
   if not tasks:continue
   with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as submit_lock:
    fcntl.flock(submit_lock,fcntl.LOCK_EX);capacity=max(0,20-len(queue()));tasks=tasks[:capacity]
    if not tasks:continue
    submit_env=os.environ.copy()
    for name in ['RUNTIME','HF_HOME','XDG_CACHE_HOME','TRITON_CACHE_DIR','TORCH_HOME']:submit_env.pop(name,None)
    submit_env['TMPDIR']='/tmp'
    job=subprocess.check_output(['sbatch','--parsable','--partition=batch','--array='+','.join(map(str,tasks)),str(HERE/'frontier'/('train.sbatch' if key=='training' else 'evaluate.sbatch'))],text=True,env=submit_env).strip().split(';')[0];state[key].append(job);print(json.dumps(dict(submitted=job,kind=key,tasks=tasks,expanded_limit=20)),flush=True)
  for stale in ['worker','accounting','exit_code']:state.pop(stale,None)
  state.update(summary=summary,evaluation_node_shards_per_model=4,phase='fixed_fit_and_feature_collection_complete' if all(v['trained'] and v['features']==v['expected'] for v in summary.values()) else 'fixed_fit_and_feature_collection_in_progress');atomic(p,state)
  active=queue();parts=set(active.values());ours=[]
  for line in subprocess.check_output(['squeue','-rh','-u','faisalf','-o','%i|%P|%T'],text=True).splitlines():
   fields=line.split('|')
   if fields[-1]=='PENDING' and any(fields[0].startswith(j+'_') for k in ['training','evaluation'] for j in state[k]):ours.append(fields[0])
  if 'service' not in parts and ours:subprocess.run(['scontrol','update','JobId='+ours.pop(0),'Partition=service','QOS=develop'],check=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--exit-code',type=int,default=0);main(p.parse_args().exit_code)
