"""Collect real repairs, grade anonymously, then test grouped augmentation."""
import json,runpy,time,subprocess
from types import SimpleNamespace
from systems.b261_measured_recovery_augmentation.run import HERE,ROOT,prepare,build
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b159_native_refinement_value.workflow import submit,queue
from systems.b152_repair_coverage.workflow import route_own

def main():
 while not (HERE/'JOBS.json').exists():time.sleep(10)
 jobs=json.loads((HERE/'JOBS.json').read_text());pairs=read(ROOT/'experiments/b252_contrastive_evidence_edits/ACCEPTED_PAIRS.jsonl')
 while not all((HERE/'records'/r['family']/(r['id']+'.json')).exists() for r in pairs):
  statuses=subprocess.check_output(['sacct','-n','-X','-j',jobs['collection'],'--format=State','--parsable2'],text=True)
  assert not any(v in statuses for v in ['FAILED','OUT_OF_MEMORY','TIMEOUT']),statuses
  route_own([jobs['collection']]);time.sleep(20)
 prepare();requests=read(HERE/'teacher/primary_inputs.jsonl')
 if not all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in requests):
  while not jobs.get('grade'):
   jobs['grade']=submit(str(HERE/'frontier/grade.sbatch'),[0]);atomic(HERE/'JOBS.json',jobs)
   if not jobs['grade']:time.sleep(20)
  while not all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in requests):
   statuses=subprocess.check_output(['sacct','-n','-X','-j',jobs['grade'],'--format=State','--parsable2'],text=True)
   assert not any(v in statuses for v in ['FAILED','OUT_OF_MEMORY','TIMEOUT']),statuses
   route_own([jobs['grade']]);time.sleep(20)
 build();runpy.run_module('systems.b261_measured_recovery_augmentation.train',run_name='__main__')
 atomic(HERE/'STATUS.json',dict(phase='augmentation_development_screen_complete',no_fresh_evaluation_claim=True))
if __name__=='__main__':main()
