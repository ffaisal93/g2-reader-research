"""Bounded-job execution; quality remains sealed until frozen runtime cost passes."""
import json,runpy,time,subprocess
from systems.b243_frozen_native_controller.collect import ROOT,HERE
from systems.b156_native_source_clean_policy.native import atomic,read
from systems.b159_native_refinement_value.workflow import submit,queue

def send(script,tasks):
 j=None
 while j is None:
  j=submit(str(HERE/'frontier'/script),tasks)
  if j is None:time.sleep(20)
 return j

def main():
 while not ((ROOT/'experiments/b242_compact_location_calibration/RESULTS.json').exists() and all(len(list((ROOT/'experiments/b240_common_candidate_policy/records'/f).glob('*.json')))==128 for f in ['q3','q35'])):time.sleep(15)
 from systems.b240_common_candidate_policy.report import main as calibrate
 calibrate()
 if not (HERE/'FROZEN.json').exists():runpy.run_module('systems.b243_frozen_native_controller.freeze',run_name='__main__')
 state=json.loads((HERE/'STATE.json').read_text()) if (HERE/'STATE.json').exists() else dict(phase='frozen',collect_jobs=[],cost_jobs=[])
 for kind,script,tasks,expected in [('collect','collect.sbatch',list(range(10)),200),('cost','cost.sbatch',list(range(8)),32)]:
  if not state[kind+'_jobs']:
   j=send(script,tasks);state[kind+'_jobs'].append(j);atomic(HERE/'STATE.json',state)
 while True:
  q=queue();complete={kind:all(len(list((HERE/('records' if kind=='collect' else 'cost')/f).glob('*.json')))==n for f in ['q3','q35']) for kind,n in [('collect',200),('cost',32)]}
  if all(complete.values()):break
  for kind,script,width,n in [('collect','collect.sbatch',5,200),('cost','cost.sbatch',4,32)]:
   active=any(any(v[0].startswith(j+'_') for j in state[kind+'_jobs']) for v in q)
   if complete[kind] or active:continue
   for j in state[kind+'_jobs']:
    states=subprocess.check_output(['sacct','-n','-X','-j',j,'--format=State','--parsable2'],text=True)
    assert not any(s in states for s in ['FAILED','OUT_OF_MEMORY']),(j,states)
   tasks=[i for i in range(2*width) if len(list((HERE/('records' if kind=='collect' else 'cost')/['q3','q35'][i//width]).glob('*.json')))<n];j=send(script,tasks);state[kind+'_jobs'].append(j);atomic(HERE/'STATE.json',state)
  time.sleep(20)
 runpy.run_module('systems.b243_frozen_native_controller.report_cost',run_name='__main__');cost=json.loads((HERE/'COST_RESULTS.json').read_text());assert all(v['passes_cost_criteria'] and v['all_runtime_checks'] and v['all_cached_candidate_reproduction'] for v in cost['families'].values()),'Runtime/cost check failed; fresh quality remains unblinded.'
 from systems.b243_frozen_native_controller.assess import prepare,report
 prepare();state['primary_grade_job']=send('grade.sbatch',[0,1]);state['phase']='one_time_fresh_quality';atomic(HERE/'STATE.json',state)
 while not all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in read(HERE/'teacher/primary_inputs.jsonl')):time.sleep(20)
 report();quality=json.loads((HERE/'QUALITY_RESULTS.json').read_text());state['phase']='fresh_primary_passed' if all(v['point_quality_qualified'] for v in quality['families'].values()) else 'fresh_primary_failed_no_policy_retuning';atomic(HERE/'STATE.json',state)
if __name__=='__main__':main()
