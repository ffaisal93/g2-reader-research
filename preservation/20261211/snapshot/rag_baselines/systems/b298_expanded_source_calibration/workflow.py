"""Resume clean calibration stages and missing frozen-primary labels, limit20."""
import fcntl,hashlib,json,subprocess
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
from systems.b292_trained_source_critic.workflow import queue
HERE=ROOT/'experiments/b298_expanded_source_calibration'
def submit(script,tasks):
 with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  if len(queue())+len(tasks)>20:return None
  j=subprocess.check_output(['sbatch','--parsable','--array='+','.join(map(str,tasks)),str(HERE/'frontier'/script)],text=True).strip().split(';')[0];print(json.dumps(dict(submitted=j,tasks=tasks)),flush=True);return j

def main():
 with (HERE/'WORKFLOW.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);state=json.loads((HERE/'STATE.json').read_text());active=queue();counts={};pending=[]
  for task in range(12):
   family=['q3','q35','gemma4_e4b'][task//4];rows=read(HERE/'inputs'/(family+'.jsonl'));rr=[r for i,r in enumerate(rows) if task%4*8<=i%32<(task%4+1)*8]
   def ready(r):
    p=HERE/'records'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json');return p.exists() and json.loads(p.read_text()).get('complete',False)
   done=sum(map(ready,rr));counts[str(task)]=dict(family=family,done=done,expected=len(rr))
   if done==len(rr) or any(j+'_'+str(task) in active for j in state['collection_jobs']):continue
   for j in state['collection_jobs']:
    status=subprocess.check_output(['sacct','-X','-n','-j',j+'_'+str(task),'--format=State','--parsable2'],text=True)
    if any(k in status for k in ['FAILED','OUT_OF_MEMORY','CANCELLED']):state.update(error_worker=j+'_'+str(task),accounting=status,counts=counts);atomic(HERE/'STATE.json',state);return
   pending.append(task)
  if pending:
   j=submit('collect.sbatch',pending)
   if j:state['collection_jobs'].append(j)
  state['counts']=counts
  if all(v['done']==v['expected'] for v in counts.values()):
   from systems.b298_expanded_source_calibration.grade import prepare
   prepare();requests=read(HERE/'teacher/primary_inputs.jsonl');done=sum((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in requests);state['primary']=dict(done=done,expected=len(requests))
   grading_active=any(j+'_0' in active for j in state.get('grading_jobs',[])) or any(j in active for j in state.get('external_grading_tasks',[]))
   if done<len(requests) and not grading_active:
    for j in state.get('grading_jobs',[]):
     status=subprocess.check_output(['sacct','-X','-n','-j',j+'_0','--format=State','--parsable2'],text=True)
     if any(k in status for k in ['FAILED','OUT_OF_MEMORY','CANCELLED']):state.update(grading_error_job=j,accounting=status);atomic(HERE/'STATE.json',state);return
    j=submit('grade.sbatch',[0])
    if j:state.setdefault('grading_jobs',[]).append(j)
   state['phase']='ready_for_frozen_readout_calibration' if done==len(requests) else 'missing_primary_labels_only'
  else:state['phase']='clean_source_stage_collection'
  atomic(HERE/'STATE.json',state)
if __name__=='__main__':main()
