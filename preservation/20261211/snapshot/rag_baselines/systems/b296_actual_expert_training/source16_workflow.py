"""Resume missing exact source UIDs, sixteen non-overlapping question shards."""
import fcntl,hashlib,json,subprocess
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
from systems.b292_trained_source_critic.workflow import queue
HERE=ROOT/'experiments/b296_actual_expert_training'
def main():
 with (HERE/'SOURCE16_WORKFLOW.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);state=json.loads((HERE/'SOURCE16_JOBS.json').read_text());rows=read(HERE/'teacher/source_inputs.jsonl');active=queue();counts={};pending=[]
  for task in range(16):
   rr=[r for r in rows if int(hashlib.sha256(r['id'].encode()).hexdigest(),16)%16==task];done=sum((HERE/'teacher/source'/(r['uid']+'.json')).exists() for r in rr);counts[str(task)]=dict(done=done,expected=len(rr))
   if done==len(rr) or any(j+'_'+str(task) in active for j in state['jobs']):continue
   for j in state['jobs']:
    status=subprocess.check_output(['sacct','-X','-n','-j',j+'_'+str(task),'--format=State','--parsable2'],text=True)
    if any(k in status for k in ['FAILED','OUT_OF_MEMORY','CANCELLED']):state.update(error_worker=j+'_'+str(task),accounting=status,counts=counts);atomic(HERE/'SOURCE16_JOBS.json',state);return
   pending.append(task)
  # Original4-shard workers own overlapping source groups and must finish.
  if any('5815475_'+str(t) in active for t in range(4)):pending=[]
  with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as submission:
   fcntl.flock(submission,fcntl.LOCK_EX);slots=max(0,20-len(queue()));tasks=pending[:slots]
   if tasks:
    j=subprocess.check_output(['sbatch','--parsable','--array='+','.join(map(str,tasks)),str(HERE/'frontier/source16.sbatch')],text=True).strip().split(';')[0];state['jobs'].append(j);print(json.dumps(dict(submitted=j,tasks=tasks)))
  state['counts']=counts;state['all_attempted']=all(v['done']==v['expected'] for v in counts.values());state['invalid_unknown_not_negative']=True;state['no_automatic_fitting']=True;atomic(HERE/'SOURCE16_JOBS.json',state)
if __name__=='__main__':main()
