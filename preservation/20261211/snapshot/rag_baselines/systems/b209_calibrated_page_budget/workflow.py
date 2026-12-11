"""Resume incomplete calibration shards and route only this study's own jobs."""
import json,time,subprocess
from pathlib import Path
from systems.b209_calibrated_page_budget.run import HERE,ROOT
from systems.b156_native_source_clean_policy.native import atomic
from systems.b159_native_refinement_value.workflow import submit,queue

def main():
 statefile=HERE/'COLLECTION_STATE.json';state=json.loads(statefile.read_text()) if statefile.exists() else dict(jobs=[json.loads((HERE/'JOB.json').read_text())['job']])
 while True:
  q=queue();counts={f:len(list((HERE/'records'/f).glob('*.json'))) for f in ['q3','q35']};atomic(HERE/'COLLECTION_PROGRESS.json',dict(counts=counts,unix=time.time()))
  if min(counts.values())==128:atomic(statefile,dict(**state,complete=True));return
  active=[x for x in q if any(x[0].startswith(str(j)+'_') for j in state['jobs'])]
  for i,f in enumerate(['q3','q35']):
   if counts[f]<128 and not any(x[0].endswith('_'+str(i)) for x in active):
    history=subprocess.run(['sacct','-n','-X','-j',','.join(str(j)+'_'+str(i) for j in state['jobs']),'--format=State','--parsable2'],text=True,capture_output=True,check=True).stdout
    assert not any(t in history for t in ['FAILED','OUT_OF_MEMORY']),history
    job=submit(str(HERE/'frontier/run.sbatch'),[i])
    if job:state['jobs'].append(job);atomic(statefile,state)
  # Short queued collection jobs can use the one user service slot when free.
  q=queue()
  if not any(x[1]=='service' and x[2] in ['RUNNING','COMPLETING','CONFIGURING'] for x in q):
   pending=[x for x in q if x[2]=='PENDING' and any(x[0].startswith(str(j)+'_') for j in state['jobs'])]
   if pending:
    subprocess.run(['scontrol','update','JobId='+pending[0][0],'Partition=service','QOS=develop'],check=True)
  time.sleep(25)
if __name__=='__main__':main()
