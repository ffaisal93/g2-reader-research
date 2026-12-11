"""Bounded continuation: generation, paired training grades, frozen calibration."""
import fcntl,json,os,subprocess,time
from pathlib import Path
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b140_broad_coverage_controller';PY=ROOT.parent/'multilingual_uncertainty/.venv/bin/python';FAMILIES=['q3','q35','gemma4_e4b']
def atomic(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
def run(module,args=None):
 with (EXP/'logs'/(module+'.log')).open('a') as out:subprocess.run([str(PY),'-m','systems.b140_broad_coverage_controller.'+module]+(args or []),cwd=ROOT,env={**os.environ,'PYTHONPATH':str(ROOT),'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'4'},stdout=out,stderr=subprocess.STDOUT,check=True)
def main():
 lock=(EXP/'WORKFLOW.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);start=time.time();n=json.loads((EXP/'data/MANIFEST.json').read_text())['questions']
 while time.time()-start<10800:
  jobs=json.loads((EXP/'JOBS.json').read_text());counts={f:len(list((EXP/'evaluation'/f/'records').glob('*.json'))) for f in FAMILIES};complete=all(v==n for v in counts.values())
  prepared=json.loads((EXP/'paired/MANIFEST.json').read_text()).get('generation_counts',{}) if (EXP/'paired/MANIFEST.json').exists() else {}
  if counts!=prepared:run('grade',['--prepare','--partial'])
  with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as submission:
   fcntl.flock(submission,fcntl.LOCK_EX);live=len(subprocess.check_output(['squeue','-rh','-u','faisalf'],text=True).splitlines())
   if jobs.get('deferred_indices') and live+len(jobs['deferred_indices'])<=20:
    indices=','.join(map(str,jobs['deferred_indices']));j=subprocess.check_output(['sbatch','--parsable','--array='+indices,str(EXP/'frontier/rollout.sbatch')],text=True).strip();jobs.setdefault('generation_retries',[]).append({'job':j,'indices':jobs.pop('deferred_indices')});atomic(EXP/'JOBS.json',jobs)
   elif (EXP/'paired/MANIFEST.json').exists() and 'judge_array' not in jobs and live+2<=20:
    j=subprocess.check_output(['sbatch','--parsable',str(EXP/'frontier/judge.sbatch')],text=True).strip();jobs['judge_array']=j;atomic(EXP/'JOBS.json',jobs)
  manifest=EXP/'paired/MANIFEST.json';required=json.loads(manifest.read_text())['unique_pairs'] if manifest.exists() else 0;graded=len(list((EXP/'paired/judgments').glob('*.json')));status={'updated_unix':time.time(),'phase':'broader_training_outcome_generation' if not complete else 'paired_teacher_training_labels','generation':counts,'required_pairs':required,'graded_pairs':graded,'reserved_test_outcomes_used':False}
  if complete and required and graded==required:
   if not (EXP/'frozen/READY.json').exists():run('learn')
   ready=json.loads((EXP/'frozen/READY.json').read_text());status['phase']='frozen_controller_ready_for_reserved_transfer' if ready['all_models_promising'] else 'calibration_needs_more_development';atomic(EXP/'STATUS.json',status);return
  atomic(EXP/'STATUS.json',status);time.sleep(30)
 raise RuntimeError('Bounded three-hour continuation reached; inspect failures and cached outputs')
if __name__=='__main__':
 try:main()
 except Exception as e:atomic(EXP/'WORKFLOW_ERROR.json',{'error':repr(e),'time':time.time()});raise
