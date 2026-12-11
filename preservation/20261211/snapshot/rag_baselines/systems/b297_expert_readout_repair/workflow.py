"""Submit only missing frozen-feature shards under the global task limit."""
import fcntl,hashlib,json,subprocess
from pathlib import Path
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
from systems.b292_trained_source_critic.workflow import queue
HERE=ROOT/'experiments/b297_expert_readout_repair'
def main():
 with (HERE/'WORKFLOW.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);state=json.loads((HERE/'STATE.json').read_text());active=queue();counts={};pending=[]
  for task in range(6):
   family=['q3','q35','gemma4_e4b'][task//2];rows=read(HERE/'inputs'/(family+'.jsonl'))
   if len(rows)!=363:counts[str(task)]=dict(family=family,phase='waiting_complete_manifest');continue
   rows=[r for i,r in enumerate(rows) if (task%2)*8<=i%16<(task%2+1)*8]
   done=sum((HERE/'features'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists() for r in rows);counts[str(task)]=dict(family=family,complete=done,expected=len(rows))
   if done==len(rows) or any(j.split(';')[0]+'_'+str(task) in active for j in state['feature_jobs']):continue
   for j in state['feature_jobs']:
    status=subprocess.check_output(['sacct','-X','-n','-j',j.split(';')[0]+'_'+str(task),'--format=State','--parsable2'],text=True)
    if any(x in status for x in ['FAILED','OUT_OF_MEMORY','CANCELLED']):state.update(error_worker=j+'_'+str(task),accounting=status,counts=counts);atomic(HERE/'STATE.json',state);return
   pending.append(task)
  with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as f:
   fcntl.flock(f,fcntl.LOCK_EX);slots=max(0,20-len(queue()));tasks=pending[:slots]
   if tasks:
    j=subprocess.check_output(['sbatch','--parsable','--array='+','.join(map(str,tasks)),str(HERE/'frontier/features.sbatch')],text=True).strip().split(';')[0];state['feature_jobs'].append(j);print(json.dumps(dict(submitted=j,tasks=tasks)))
  state['counts']=counts;state['no_fitting_automatic']=True;atomic(HERE/'STATE.json',state)
if __name__=='__main__':main()
