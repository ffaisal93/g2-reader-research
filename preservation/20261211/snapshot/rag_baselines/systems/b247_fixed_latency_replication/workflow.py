"""One independent fixed timing replication; frozen method and sealed quality."""
import json,time,subprocess
import numpy as np
from pathlib import Path
from systems.b244_supported_raw_text_editor.data import ROOT,HERE as PARENT
from systems.b156_native_source_clean_policy.native import atomic,read
from systems.b159_native_refinement_value.workflow import submit,queue
from systems.b226_discrete_controller_cost_panel.report import interval
HERE=ROOT/'experiments/b247_fixed_latency_replication';GH=PARENT/'confirmation'
def send(script,tasks):
 j=None
 while j is None:
  j=submit(str(script),tasks)
  if j is None:time.sleep(15)
 return j
def active(jobs):return any(any(r[0].startswith(j+'_') for j in jobs) for r in queue())
def main():
 while not (HERE/'JOB.json').exists():time.sleep(5)
 jobs=[json.loads((HERE/'JOB.json').read_text())['job']];grades=[send(PARENT/'frontier/fresh_grade.sbatch',[0,1])];atomic(HERE/'STATE.json',dict(phase='independent_fixed128_cost',measurement_jobs=jobs,grade_jobs=grades))
 while len(list((HERE/'records/q35').glob('*.json')))<128:
  if not active(jobs):
   for j in jobs:
    status=subprocess.check_output(['sacct','-n','-X','-j',j,'--format=State','--parsable2'],text=True);assert not any(v in status for v in ['FAILED','OUT_OF_MEMORY']),(j,status)
   jobs.append(send(HERE/'frontier/run.sbatch',list(range(16))));atomic(HERE/'STATE.json',dict(phase='complete_missing_fixed_cases',measurement_jobs=jobs,grade_jobs=grades))
  time.sleep(15)
 rows=[json.loads(p.read_text()) for p in sorted((HERE/'records/q35').glob('*.json'))];checks=[]
 for r in rows:
  import hashlib
  v=json.loads((PARENT/'fresh/q35'/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text());checks.append(all(r['checks'].values()) and v['answer']==r['modes']['controller']['answer'] and abs(v['comparison_score']-r['modes']['controller']['comparison_score'])<1e-6);r['modes']['adaptive']=r['modes']['controller']
 cost={}
 for k in ['gpu_seconds','response_seconds']:
  b=float(np.mean([r['modes']['reference'][k] for r in rows]));a=float(np.mean([r['modes']['controller'][k] for r in rows]));cost[k]=dict(reference_mean=b,controller_mean=a,saving_percent=100*(1-a/b),source_bootstrap=interval(rows,k,'source',247),host_bootstrap=interval(rows,k,'host',248))
 passed=all(checks) and all(v['saving_percent']>=5 and min(v['source_bootstrap']['saving_percentile95'][0],v['host_bootstrap']['saving_percentile95'][0])>0 for v in cost.values());atomic(HERE/'COST_RESULTS.json',dict(family='q35',cases=128,independent_of_initial32=True,original32_not_pooled=True,all_reproduction_checks=all(checks),cost=cost,passes_cost_criteria=passed,one_replication_only=True))
 if not passed:
  for j in grades:subprocess.run(['scancel',j],check=False)
  atomic(HERE/'VERIFICATION.json',dict(both_families_pass=False,reason='The single fixed independent timing replication did not pass. No further sample extension, secondary answer-quality scoring not run.'));return
 from systems.b244_supported_raw_text_editor.fresh_assess import prepare,report
 prepare();atomic(HERE/'STATE.json',dict(phase='secondary_quality_after_independent_cost_pass',measurement_jobs=jobs,grade_jobs=grades))
 while not all((GH/'teacher/primary'/(r['uid']+'.json')).exists() for r in read(GH/'teacher/primary_inputs.jsonl')):
  if not active(grades):
   for p in (GH/'teacher/claims').glob('*'):
    o=p/'owner.json'
    if o.exists():o.unlink();p.rmdir()
   grades.append(send(PARENT/'frontier/fresh_grade.sbatch',[0,1]));atomic(HERE/'STATE.json',dict(phase='complete_fixed_quality_requests',measurement_jobs=jobs,grade_jobs=grades))
  time.sleep(15)
 report();quality=json.loads((GH/'QUALITY_RESULTS.json').read_text())
 if not all(v['point_quality_qualified'] for v in quality['families'].values()):atomic(HERE/'VERIFICATION.json',dict(both_families_pass=False,reason='Frozen secondary quality criterion failed; no policy retuning.',quality=quality,cost_replication_passed=True));return
 from systems.b244_supported_raw_text_editor.fresh_paired import prepare as pair_prepare,report as pair_report
 pair_prepare();paired_job=send(PARENT/'frontier/fresh_paired.sbatch',[0,1]);atomic(HERE/'PAIRED_JOB.json',dict(job=paired_job))
 while not all((GH/'paired/grades'/(r['uid']+'.json')).exists() for r in read(GH/'paired/INPUTS.jsonl')):time.sleep(15)
 pair_report();pair=json.loads((GH/'PAIRED_RESULTS.json').read_text());initial=json.loads((PARENT/'COST_RESULTS.json').read_text());checks={f:dict(primary_quality=quality['families'][f]['point_quality_qualified'],cost=initial['families'][f]['passes_cost_criteria'] if f=='q3' else passed,both_paired_orders=all(v['both_orders_nondegradation_1pp'] for v in pair['families'][f].values())) for f in ['q3','q35']};atomic(HERE/'VERIFICATION.json',dict(families=checks,both_families_pass=all(all(v.values()) for v in checks.values()),scope='Native pilot,200 answer-quality cases/family; Qwen3 cost32, Qwen3.5 one independent balanced cost replication128. Report initial inconclusive32 separately. Not full2271 or formal population noninferiority.',model_and_thresholds_unchanged=True,online_teacher=False))
if __name__=='__main__':main()
