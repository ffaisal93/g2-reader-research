import json,runpy,time,subprocess
from systems.b263_source_checked_recovery.run import HERE,build
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b152_repair_coverage.workflow import route_own

def main():
 while not (HERE/'JOBS.json').exists():time.sleep(10)
 job=json.loads((HERE/'JOBS.json').read_text())['grade'];rows=read(HERE/'INPUTS.jsonl')
 while not all((HERE/'labels'/(r['uid']+'.json')).exists() for r in rows):
  states=subprocess.check_output(['sacct','-n','-X','-j',job,'--format=State','--parsable2'],text=True)
  assert not any(v in states for v in ['FAILED','TIMEOUT','OUT_OF_MEMORY']),states
  route_own([job]);time.sleep(20)
 build();runpy.run_module('systems.b263_source_checked_recovery.train',run_name='__main__');atomic(HERE/'STATUS.json',dict(phase='source_checked_augmentation_development_screen_complete',no_fresh_test_claim=True))
if __name__=='__main__':main()
