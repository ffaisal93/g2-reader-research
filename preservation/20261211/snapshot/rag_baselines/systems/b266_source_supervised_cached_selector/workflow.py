import hashlib,json,runpy,time,subprocess
from systems.b266_source_supervised_cached_selector.data import HERE,ROOT
from systems.b156_native_source_clean_policy.native import atomic
from systems.b159_native_refinement_value.workflow import submit,queue
from systems.b152_repair_coverage.workflow import route_own

def done(task):
 family=['q3','q35'][task]
 return (HERE/'training'/family/'TRAINING_COMPLETE.json').exists() and all(len(list((HERE/'calibration'/family/m).glob('*.json')))==128 for m in ['public','trained'])

def main():
 while not (ROOT/'experiments/b265_source_aware_policy_labels/LABEL_AUDIT.json').exists():time.sleep(20)
 if not (HERE/'DATA_AUDIT.json').exists():runpy.run_module('systems.b266_source_supervised_cached_selector.data',run_name='__main__')
 if not (HERE/'TRAINING_FROZEN.json').exists():atomic(HERE/'TRAINING_FROZEN.json',dict(files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [*list((ROOT/'systems/b266_source_supervised_cached_selector').glob('*.py')),*list((HERE/'data').glob('*.jsonl'))]},natural_question_pool_per_model=128,actual_data_audit=json.loads((HERE/"DATA_AUDIT.json").read_text()),epoch=1,query_only_rank=8,learning_rate=5e-5,source_checked_interventions_only=True,calibration_has_been_used_in_prior_development=True,no_eval_weight_updates=True))
 path=HERE/'TRAINING_JOBS.json';state=json.loads(path.read_text()) if path.exists() else dict(jobs=[])
 while not all(done(t) for t in [0,1]):
  active={v[0] for v in queue()};missing=[]
  for t in [0,1]:
   if done(t) or any(j+'_'+str(t) in active for j in state['jobs']):continue
   for j in state['jobs']:
    states=subprocess.check_output(['sacct','-n','-X','-j',j+'_'+str(t),'--format=State','--parsable2'],text=True);assert not any(v in states for v in ['FAILED','OUT_OF_MEMORY']),states
   missing.append(t)
  if missing:
   j=submit(str(HERE/'frontier/train.sbatch'),missing)
   if j:state['jobs'].append(j)
  route_own(state['jobs']);atomic(path,state);time.sleep(20)
 runpy.run_module('systems.b266_source_supervised_cached_selector.report',run_name='__main__');atomic(HERE/'STATUS.json',dict(phase='query_only_selector_development_screen_complete',no_actual_serving_claim=True))
if __name__=='__main__':main()
