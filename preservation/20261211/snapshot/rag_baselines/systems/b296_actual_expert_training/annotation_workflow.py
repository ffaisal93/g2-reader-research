"""Finite missing-label resumption; invalid source labels are not retried as failures."""
import fcntl,hashlib,json,subprocess
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
from systems.b292_trained_source_critic.workflow import queue
HERE=ROOT/'experiments/b296_actual_expert_training'
def main():
 if (HERE/'SOURCE16_JOBS.json').exists():
  from systems.b296_actual_expert_training.source16_workflow import main as resumed
  return resumed()
 with (HERE/'ANNOTATION_WORKFLOW.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);state=json.loads((HERE/'ANNOTATION_JOBS.json').read_text());active=queue();counts={};pending=[]
  for task in range(8):
   mode='source' if task<4 else 'primary';rows=read(HERE/'teacher'/(mode+'_inputs.jsonl'));rows=[r for r in rows if int(hashlib.sha256(r['id'].encode()).hexdigest(),16)%4==task%4];done=sum((HERE/'teacher'/mode/(r['uid']+'.json')).exists() for r in rows);counts[str(task)]=dict(mode=mode,done=done,expected=len(rows))
   if done==len(rows) or any(j+'_'+str(task) in active for j in state['jobs']):continue
   for j in state['jobs']:
    status=subprocess.check_output(['sacct','-X','-n','-j',j+'_'+str(task),'--format=State','--parsable2'],text=True)
    if any(k in status for k in ['FAILED','OUT_OF_MEMORY','CANCELLED']):state.update(error_worker=j+'_'+str(task),accounting=status,counts=counts);atomic(HERE/'ANNOTATION_JOBS.json',state);return
   pending.append(task)
  with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as submission:
   fcntl.flock(submission,fcntl.LOCK_EX);slots=max(0,20-len(queue()));tasks=pending[:slots]
   if tasks:
    j=subprocess.check_output(['sbatch','--parsable','--array='+','.join(map(str,tasks)),str(HERE/'frontier/annotate.sbatch')],text=True).strip().split(';')[0];state['jobs'].append(j);print(json.dumps(dict(submitted=j,tasks=tasks)))
  state['counts']=counts;state['all_attempted']=all(v['done']==v['expected'] for v in counts.values());state['invalid_unknown_not_negative']=True;state['no_automatic_fitting']=True;atomic(HERE/'ANNOTATION_JOBS.json',state)
if __name__=='__main__':main()
