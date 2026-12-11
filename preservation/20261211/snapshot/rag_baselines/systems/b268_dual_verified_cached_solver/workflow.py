"""Train once; fan calibration out over short eight-GPU nodes; grade afterward."""
import hashlib,json,runpy,time,subprocess
from systems.b268_dual_verified_cached_solver.data import HERE,ROOT
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b159_native_refinement_value.workflow import submit,queue
from systems.b152_repair_coverage.workflow import route_own

def statuses(j):return subprocess.check_output(['sacct','-n','-X','-j',j,'--format=State','--parsable2'],text=True)
def train_done(t):return (HERE/'training'/['q3','q35'][t]/'TRAINING_COMPLETE.json').exists()
def eval_done(t):
 f=['q3','q35'][t//8];node=t%8;rows=[r for r in read(HERE/'data'/(f+'.jsonl')) if r['split']=='calibration'];selected=[r for i,r in enumerate(rows) if i%64 in range(node*8,node*8+8)]
 return all((HERE/'calibration'/f/m/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists() for r in selected for m in ['public','trained'])

def main():
 assert (HERE/'DATA_AUDIT.json').exists();path=HERE/'STATE.json';state=json.loads(path.read_text()) if path.exists() else dict(training=[],evaluation=[],grading=[],phase='dual_verified_training')
 if not (HERE/'FROZEN.json').exists():
  files=[*list((ROOT/'systems/b268_dual_verified_cached_solver').glob('*.py')),ROOT/'systems/b267_cached_adaptive_solver/core.py',ROOT/'systems/b262_cached_visual_selector/smoke.py',*list((HERE/'data').glob('*.jsonl'))];atomic(HERE/'FROZEN.json',dict(files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},data_audit=json.loads((HERE/'DATA_AUDIT.json').read_text()),epoch=1,rank=8,alpha=16,lr=5e-5,seed=262,base_prefix_frozen=True,no_calibration_weight_updates=True,calibration_sharding_changes_no_model_or_budget=True))
 while not all(eval_done(t) for t in range(16)):
  state['phase']='training_and_ready_family_calibration'
  for phase,total,done,script in [('training',2,train_done,'train.sbatch'),('evaluation',16,eval_done,'evaluate.sbatch')]:
   active={v[0] for v in queue()};missing=[]
   for t in range(total):
    if done(t) or any(j+'_'+str(t) in active for j in state[phase]):continue
    if phase=='evaluation' and not train_done(t//8):continue
    for j in state[phase]:
     s=statuses(j+'_'+str(t));assert not any(v in s for v in ['FAILED','OUT_OF_MEMORY']),(j,t,s)
    missing.append(t)
   room=20-len(active)
   if missing and room>0:
    j=submit(str(HERE/'frontier'/script),missing[:room])
    if j:state[phase].append(j)
  if all(train_done(t) for t in range(2)) and not state['grading'] and 20-len(queue())>=4:
   j=submit(str(HERE/'frontier/grade.sbatch'),list(range(4)))
   if j:state['grading'].append(j)
  route_own(state['training']+state['evaluation']+state['grading']);atomic(path,state);time.sleep(20)
 from systems.b268_dual_verified_cached_solver.grade import prepare
 prepare();requests=read(HERE/'teacher/primary_inputs.jsonl');state['phase']='offline_primary_grading'
 while not all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in requests):
  active={v[0] for v in queue()}
  if not any(any(x.startswith(j+'_') for x in active) for j in state['grading']):
   for j in state['grading']:assert not any(v in statuses(j) for v in ['FAILED','OUT_OF_MEMORY']),statuses(j)
   j=submit(str(HERE/'frontier/grade.sbatch'),list(range(4)))
   if j:state['grading'].append(j)
  route_own(state['grading']);atomic(path,state);time.sleep(20)
 runpy.run_module('systems.b268_dual_verified_cached_solver.report',run_name='__main__')
 from systems.b268_dual_verified_cached_solver import source_audit
 source_audit.prepare();requests=read(HERE/'source_audit/INPUTS.jsonl');state.setdefault('source_audit_jobs',[]);state['phase']='frozen_selected_change_source_audit';atomic(path,state)
 while not all((HERE/'source_audit/labels'/(r['uid']+'.json')).exists() for r in requests):
  active={v[0] for v in queue()}
  if not any(any(x.startswith(j+'_') for x in active) for j in state['grading']+state['source_audit_jobs']):
   j=submit(str(HERE/'frontier/source_audit.sbatch'),[0])
   if j:state['source_audit_jobs'].append(j)
  route_own(state['source_audit_jobs']);atomic(path,state);time.sleep(20)
 source_audit.report();state['phase']='development_primary_and_source_checks_complete_actual_cost_and_fresh_confirmation_still_required';atomic(path,state)
if __name__=='__main__':main()
