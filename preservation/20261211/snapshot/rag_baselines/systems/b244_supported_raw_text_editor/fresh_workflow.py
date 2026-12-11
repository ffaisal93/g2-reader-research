import json,time,subprocess,runpy
from systems.b244_supported_raw_text_editor.data import ROOT,HERE
from systems.b156_native_source_clean_policy.native import atomic,read
from systems.b159_native_refinement_value.workflow import submit,queue
GH=HERE/'confirmation'
def send(script,tasks):
 j=None
 while j is None:
  j=submit(str(HERE/'frontier'/script),tasks)
  if j is None:time.sleep(15)
 return j
def active(jobs):return any(any(v[0].startswith(j+'_') for j in jobs) for v in queue())
def run():
 assert (HERE/'RUNTIME_SMOKE_PASS.json').exists();assert not (GH/'STATE.json').exists(),'Do not start duplicate confirmation coordinators.';state=dict(phase='frozen_secondary',collect_jobs=[],cost_jobs=[],grade_jobs=[])
 for kind,script,tasks in [('collect','fresh.sbatch',list(range(10))),('cost','cost.sbatch',list(range(8))),('grade','fresh_grade.sbatch',[0,1])]:
  state[kind+'_jobs'].append(send(script,tasks));atomic(GH/'STATE.json',state)
 while True:
  done={kind:all(len(list((HERE/path/f).glob('*.json')))==n for f in ['q3','q35']) for kind,path,n in [('collect','fresh',200),('cost','cost',32)]}
  if all(done.values()):break
  for kind,script,path,width,n in [('collect','fresh.sbatch','fresh',5,200),('cost','cost.sbatch','cost',4,32)]:
   if done[kind] or active(state[kind+'_jobs']):continue
   for j in state[kind+'_jobs']:
    status=subprocess.check_output(['sacct','-n','-X','-j',j,'--format=State','--parsable2'],text=True);assert not any(v in status for v in ['FAILED','OUT_OF_MEMORY']),(j,status)
   tasks=[i for i in range(2*width) if len(list((HERE/path/['q3','q35'][i//width]).glob('*.json')))<n];state[kind+'_jobs'].append(send(script,tasks));atomic(GH/'STATE.json',state)
  time.sleep(15)
 runpy.run_module('systems.b244_supported_raw_text_editor.report_cost',run_name='__main__');cost=json.loads((HERE/'COST_RESULTS.json').read_text());passed=all(v['passes_cost_criteria'] and v['all_runtime_checks'] and v['all_cached_candidate_reproduction'] for v in cost['families'].values())
 if not passed:
  for j in state['grade_jobs']:subprocess.run(['scancel',j],check=False)
  atomic(GH/'VERIFICATION.json',dict(both_families_pass=False,reason='Runtime/cost criterion failed; secondary fresh quality remains sealed.'));return
 from systems.b244_supported_raw_text_editor.fresh_assess import prepare,report
 prepare();state['phase']='secondary_quality_after_cost_pass';atomic(GH/'STATE.json',state)
 while not all((GH/'teacher/primary'/(r['uid']+'.json')).exists() for r in read(GH/'teacher/primary_inputs.jsonl')):
  if not active(state['grade_jobs']):
   for p in (GH/'teacher/claims').glob('*'):
    owner=p/'owner.json'
    if owner.exists():owner.unlink();p.rmdir()
   state['grade_jobs'].append(send('fresh_grade.sbatch',[0,1]));atomic(GH/'STATE.json',state)
  time.sleep(15)
 report();quality=json.loads((GH/'QUALITY_RESULTS.json').read_text());state['phase']='secondary_primary_passed' if all(v['point_quality_qualified'] for v in quality['families'].values()) else 'secondary_primary_failed_no_retuning';atomic(GH/'STATE.json',state)
 if state['phase']!='secondary_primary_passed':atomic(GH/'VERIFICATION.json',dict(both_families_pass=False,reason='Precommitted secondary fresh primary quality floor failed.',quality=quality));return
 from systems.b244_supported_raw_text_editor.fresh_paired import prepare as pair_prepare,report as pair_report
 pair_prepare();state['paired_job']=send('fresh_paired.sbatch',[0,1]);state['phase']='blinded_secondary_pairs';atomic(GH/'STATE.json',state)
 while not all((GH/'paired/grades'/(r['uid']+'.json')).exists() for r in read(GH/'paired/INPUTS.jsonl')):time.sleep(15)
 pair_report();paired=json.loads((GH/'PAIRED_RESULTS.json').read_text());checks={f:dict(cost=cost['families'][f]['passes_cost_criteria'],runtime=cost['families'][f]['all_runtime_checks'],quality=quality['families'][f]['point_quality_qualified'],both_paired_orders=all(v['both_orders_nondegradation_1pp'] for v in paired['families'][f].values())) for f in ['q3','q35']};atomic(GH/'VERIFICATION.json',dict(families=checks,both_families_pass=all(all(v.values()) for v in checks.values()),scope='Predeclared secondary native pilot,200 fresh questions/family and32 matched warm cost cases/family; not historical2271 benchmark or population guarantee.',online_teacher=False))
if __name__=='__main__':run()
