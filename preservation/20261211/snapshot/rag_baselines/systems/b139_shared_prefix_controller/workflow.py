"""Continue through validation and real conditional execution, respecting20 jobs total."""
import fcntl,json,os,subprocess,time
from pathlib import Path
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b139_shared_prefix_controller';PY=ROOT.parent/'multilingual_uncertainty/.venv/bin/python';FAMILIES=['q3','q35','gemma4_e4b']
def atomic(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
def enough(n):
 p=EXP/'canonical/MANIFEST.json'
 if not p.exists():return False
 v=json.loads(p.read_text());done={p.name.removeprefix('anonymous__').removesuffix('.json') for p in (EXP/'canonical/judgments').glob('anonymous__*.json')}
 return v['questions']>=n and set(v['requests'])<=done
def run(module,extra=None):
 with (EXP/'logs'/(module+'.log')).open('a') as out:subprocess.run([str(PY),'-m','systems.b139_shared_prefix_controller.'+module]+(extra or []),cwd=ROOT,env={**os.environ,'PYTHONPATH':str(ROOT),'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'4'},stdout=out,stderr=subprocess.STDOUT,check=True)
def submit_confirmation():
 jobs=json.loads((EXP/'JOBS.json').read_text())
 ready=all(len(list((EXP/'evaluation'/f/'records').glob('*.json')))==320 and len(list((EXP/'timing'/f).glob('*.json')))==96 for f in FAMILIES)
 if ready and 'confirmation_judge_array' not in jobs:run('grade',['--expected','320'])
 with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);live=len(subprocess.check_output(['squeue','-rh','-u','faisalf'],text=True).splitlines())
  if 'confirmation_array' not in jobs:
   if live+18>20:return
   gen=subprocess.check_output(['sbatch','--parsable',str(EXP/'frontier/confirmation.sbatch')],text=True).strip();timing=subprocess.check_output(['sbatch','--parsable','--array=0-5',str(EXP/'frontier/timing.sbatch')],text=True).strip();jobs.update(confirmation_array=gen,timing_first_array=timing);atomic(EXP/'JOBS.json',jobs);return
  if 'timing_second_array' not in jobs and live+6<=20:
   timing=subprocess.check_output(['sbatch','--parsable','--array=6-11',str(EXP/'frontier/timing.sbatch')],text=True).strip();jobs['timing_second_array']=timing;atomic(EXP/'JOBS.json',jobs);return
  if ready and 'confirmation_judge_array' not in jobs and live+1<=20:
   judge=subprocess.check_output(['sbatch','--parsable','--time=00:15:00','--export=ALL,EXPECTED_RECORDS=320',str(EXP/'frontier/judge.sbatch')],text=True).strip();jobs['confirmation_judge_array']=judge;atomic(EXP/'JOBS.json',jobs)
def main():
 lock=(EXP/'WORKFLOW.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);start=time.time()
 while time.time()-start<10800:
  manifest=EXP/'canonical/MANIFEST.json';v=json.loads(manifest.read_text()) if manifest.exists() else {};status={'updated_unix':time.time(),'complete_predictions':{f:len(list((EXP/'evaluation'/f/'records').glob('*.json'))) for f in FAMILIES},'canonical_requests':len(v.get('requests',[])),'canonical_grades':len(list((EXP/'canonical/judgments').glob('*.json'))),'success_verified':False}
  if (EXP/'NEEDS_MORE_DEVELOPMENT.json').exists():status['phase']='training_improvement_needed_before_any_confirmation';atomic(EXP/'STATUS.json',status);return
  if enough(224) and not (EXP/'frozen/READY.json').exists():run('learn')
  if (EXP/'frozen/READY.json').exists():submit_confirmation();status['phase']='frozen_policy_fresh_confirmation'
  else:status['phase']='shared_prefix_development'
  if enough(320) and all(len(list((EXP/'timing'/f).glob('*.json')))==96 for f in FAMILIES):run('report');status['phase']='confirmation_and_actual_conditional_execution_complete';atomic(EXP/'STATUS.json',status);return
  jobs=json.loads((EXP/'JOBS.json').read_text());j=jobs.get('confirmation_judge_array',jobs['judge_array']);reason=subprocess.run(['squeue','-h','-j',j,'-o','%r'],capture_output=True,text=True).stdout
  if 'DependencyNeverSatisfied' in reason:raise RuntimeError('A prerequisite failed; diagnose logs and resume cached stages without changing the frozen policy')
  atomic(EXP/'STATUS.json',status);time.sleep(30)
 raise RuntimeError('Three-hour workflow limit reached; inspect status before resuming')
if __name__=='__main__':
 try:main()
 except Exception as e:atomic(EXP/'WORKFLOW_ERROR.json',{'error':repr(e),'time':time.time()});raise
