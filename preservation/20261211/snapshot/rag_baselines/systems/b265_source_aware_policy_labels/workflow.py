import json,time,subprocess
from systems.b265_source_aware_policy_labels.run import HERE,report
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b159_native_refinement_value.workflow import submit,queue
from systems.b152_repair_coverage.workflow import route_own

def main():
 while not (HERE/'JOBS.json').exists():time.sleep(10)
 rows=read(HERE/'INPUTS.jsonl');path=HERE/'STATE.json';state=json.loads(path.read_text()) if path.exists() else dict(jobs=[json.loads((HERE/'JOBS.json').read_text())['grade']])
 while not all((HERE/'labels'/(r['uid']+'.json')).exists() for r in rows):
  active={v[0] for v in queue()}
  if not any(any(x.startswith(j+'_') for x in active) for j in state['jobs']):
   for j in state['jobs']:
    statuses=subprocess.check_output(['sacct','-n','-X','-j',j,'--format=State','--parsable2'],text=True);assert not any(v in statuses for v in ['FAILED','OUT_OF_MEMORY']),statuses
   missing=[i for i in range(8) if any(not (HERE/'labels'/(r['uid']+'.json')).exists() for r in rows[i::8])];j=submit(str(HERE/'frontier/grade.sbatch'),missing)
   if j:state['jobs'].append(j)
  route_own(state['jobs']);atomic(path,state);time.sleep(20)
 report();atomic(HERE/'STATUS.json',dict(phase='source_aware_training_and_validation_labels_complete',no_student_performance_claim=True))
if __name__=='__main__':main()
