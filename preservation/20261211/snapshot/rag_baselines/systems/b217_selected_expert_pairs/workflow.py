"""Grade only newly generated FIT outcomes, then expose exact expert pairs."""
import json,time
from systems.b217_selected_expert_pairs.data import HERE,prepare
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b159_native_refinement_value.workflow import submit

def main():
 while True:
  paths=list((HERE/'states/fit/q3').glob('*.json'))
  if len(paths)==512 and all(json.loads(p.read_text()).get('complete') for p in paths):break
  time.sleep(25)
 prepare();pending=[r for r in read(HERE/'teacher/primary_inputs.jsonl') if not (HERE/'teacher/primary'/(r['uid']+'.json')).exists()]
 if pending:
  job=None
  while job is None:
   job=submit(str(HERE/'frontier/grade.sbatch'),[0])
   if job is None:time.sleep(25)
  atomic(HERE/'GRADE_JOB.json',dict(job=job,new_annotations=len(pending)))
 while not all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in read(HERE/'teacher/primary_inputs.jsonl')):time.sleep(25)
 atomic(HERE/'READY.json',dict(fit_each=512,calibration_each=128,all_expert_outcomes_graded=True,confirmation_used=False))
if __name__=='__main__':main()
