import json,runpy,time,subprocess
from systems.b252_contrastive_evidence_edits.run import HERE
from systems.b156_native_source_clean_policy.native import atomic,read
from systems.b159_native_refinement_value.workflow import submit,queue

def main():
 while not (HERE/'SEEDS.jsonl').exists():time.sleep(10)
 path=HERE/'RESUME_STATE.json';state=json.loads(path.read_text()) if path.exists() else dict(jobs=[json.loads((HERE/'JOB.json').read_text())['job']],initial_single_shard_job=json.loads((HERE/'JOB.json').read_text())['job'])
 while not all((HERE/'labels'/(r['uid']+'.json')).exists() for r in read(HERE/'SEEDS.jsonl')):
  active={r[0] for r in queue()}
  if not any(any(v.startswith(j+'_') for v in active) for j in state['jobs']):
   for j in state['jobs']:
    statuses=subprocess.check_output(['sacct','-n','-X','-j',j,'--format=State','--parsable2'],text=True)
    assert not any(v in statuses for v in ['FAILED','OUT_OF_MEMORY']),dict(job=j,states=statuses)
   rows=read(HERE/'SEEDS.jsonl');tasks=[i for i in range(2) if any(not (HERE/'labels'/(r['uid']+'.json')).exists() for r in rows[i::2])];j=submit(str(HERE/'frontier/grade.sbatch'),tasks)
   if j:state['jobs'].append(j)
  atomic(path,state)
  time.sleep(20)
 from systems.b252_contrastive_evidence_edits.run import report
 report()
if __name__=='__main__':main()
