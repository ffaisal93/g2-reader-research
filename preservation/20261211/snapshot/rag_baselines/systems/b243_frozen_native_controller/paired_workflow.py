import json,time
from systems.b243_frozen_native_controller.collect import HERE
from systems.b243_frozen_native_controller.paired import prepare,report
from systems.b156_native_source_clean_policy.native import atomic,read
from systems.b159_native_refinement_value.workflow import submit
while not (HERE/'QUALITY_RESULTS.json').exists():time.sleep(20)
quality=json.loads((HERE/'QUALITY_RESULTS.json').read_text())
if all(v['point_quality_qualified'] for v in quality['families'].values()):
 prepare();j=None
 while j is None:
  j=submit(str(HERE/'frontier/paired.sbatch'),[0,1])
  if j is None:time.sleep(20)
 atomic(HERE/'PAIRED_JOB.json',dict(job=j))
 while not all((HERE/'paired/grades'/(r['uid']+'.json')).exists() for r in read(HERE/'paired/INPUTS.jsonl')):time.sleep(20)
 report();paired=json.loads((HERE/'PAIRED_RESULTS.json').read_text());cost=json.loads((HERE/'COST_RESULTS.json').read_text());checks={f:dict(primary_quality=quality['families'][f]['point_quality_qualified'],cost=cost['families'][f]['passes_cost_criteria'],runtime=cost['families'][f]['all_runtime_checks'] and cost['families'][f]['all_cached_candidate_reproduction'],both_paired_orders=all(v['both_orders_nondegradation_1pp'] for v in paired['families'][f].values())) for f in ['q3','q35']};atomic(HERE/'VERIFICATION.json',dict(families=checks,both_families_pass=all(all(v.values()) for v in checks.values()),scope='Source-disjoint native pilot,200 fresh questions/model and32 matched warm cost cases/model. Not the historical2271 full benchmark or formal population noninferiority.',frozen_policy=True,online_teacher=False))
else:atomic(HERE/'VERIFICATION.json',dict(both_families_pass=False,reason='Fresh primary quality criterion failed. No threshold/prompt retuning on this test cohort.',scope='Native confirmation only; full historical result tables unchanged.',quality=quality))
