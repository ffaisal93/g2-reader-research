import json,runpy,subprocess,time
from systems.b260_observed_candidate_selection.features import HERE
from systems.b156_native_source_clean_policy.native import atomic
from systems.b159_native_refinement_value.workflow import queue,submit
def main():
 while not (HERE/'JOBS.json').exists():time.sleep(10)
 path=HERE/'RESUME_STATE.json';state=json.loads(path.read_text()) if path.exists() else dict(jobs=[json.loads((HERE/'JOBS.json').read_text())['feature_job']])
 while not all(len(list((HERE/'features'/s/f).glob('*.json')))==n for s,n in [('fit',512),('calibration',128)] for f in ['q3','q35']):
  active={r[0] for r in queue()}
  if not any(any(v.startswith(j+'_') for v in active) for j in state['jobs']):
   for j in state['jobs']:
    statuses=subprocess.check_output(['sacct','-n','-X','-j',j,'--format=State','--parsable2'],text=True);assert not any(v in statuses for v in ['FAILED','OUT_OF_MEMORY']),(j,statuses)
   tasks=[i for i,f in enumerate(['q3','q35']) if sum(len(list((HERE/'features'/s/f).glob('*.json'))) for s in ['fit','calibration'])<640];j=submit(str(HERE/'frontier/features.sbatch'),tasks)
   if j:state['jobs'].append(j)
  atomic(path,state);time.sleep(20)
 runpy.run_module('systems.b260_observed_candidate_selection.train',run_name='__main__')
if __name__=='__main__':main()
