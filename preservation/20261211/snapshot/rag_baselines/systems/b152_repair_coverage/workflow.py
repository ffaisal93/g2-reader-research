"""Training-only coordinator. Never submits fresh confirmation automatically."""
import fcntl,json,subprocess,time
from pathlib import Path
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');HERE=ROOT/'experiments/b152_repair_coverage';PY='/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python';F=['q3','q35','gemma4_e4b']
def status(phase,**kwargs):
 v=dict(phase=phase,time=time.time(),fresh_evaluation_answers_generated=False,quality_success_demonstrated=False,**kwargs);(HERE/'STATUS.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v),flush=True)
def run(module):subprocess.run([PY,'-m','systems.b152_repair_coverage.'+module],cwd=ROOT,check=True)
def submit(script,extra=(),count=1):
 with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);n=len(subprocess.check_output(['squeue','-rh','-u','faisalf','-o','%i']).decode().splitlines())
  if n+count>20:return None
  return subprocess.check_output(['sbatch','--parsable',*extra,str(HERE/'frontier'/script)]).decode().strip().split(';')[0]
def route_own(jobs):
 queue=subprocess.check_output(['squeue','-rh','-u','faisalf','-o','%i|%P|%T']).decode().splitlines();parts=[line.split('|')[1] for line in queue];pending=[line.split('|')[0] for line in queue if line.split('|')[2]=='PENDING' and any(line.split('|')[0]==j or line.split('|')[0].startswith(j+'_') for j in jobs)]
 for part,qos in [('service','develop'),('extended','normal')]:
  if part not in parts and pending:
   job=pending.pop(0);r=subprocess.run(['scontrol','update','JobId='+job,'Partition='+part,'QOS='+qos],capture_output=True,text=True);print(json.dumps({'routed_own_job':job,'partition':part,'rc':r.returncode,'error':r.stderr}),flush=True)
def terminal_failure(job):
 lines=subprocess.check_output(['sacct','-X','-j',job,'-n','-P','-o','State']).decode().splitlines();return any(any(s in line for s in ['FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY','NODE_FAIL']) for line in lines)
def main():
 jobs=json.loads((HERE/'JOBS.json').read_text())
 while True:
  teacher=len(list((HERE/'teacher').glob('*.json')));replays=len(list((HERE/'replay').glob('*.json')));parents={(r['family'],r['id']):r for r in map(json.loads,(HERE/'parents.jsonl').read_text().splitlines())};from systems.b152_repair_coverage.normalize import variants
  expected=sum(len(variants(parents[(v['family'],v['id'])],v)) for v in (json.loads(p.read_text()) for p in (HERE/'teacher').glob('*.json')));status('teacher_and_solver_replay',teacher=teacher,expected_parents=192,replays=replays,expected_replays_if_teacher_complete=expected)
  if teacher==192 and replays==expected:break
  for j in [jobs['teacher'],*jobs['replay'].values()]:
   if terminal_failure(j):raise RuntimeError('Incomplete stage job '+j+' failed; inspect artifacts before retrying')
  route_own(list(jobs['replay'].values()));time.sleep(25)
 run('labels')
 if 'grading' not in jobs:
  while True:
   j=submit('judge.sbatch',count=2)
   if j:break
   time.sleep(25)
  jobs['grading']=j;(HERE/'JOBS.json').write_text(json.dumps(jobs,indent=2)+'\n')
 while True:
  req=list(map(json.loads,(HERE/'primary/diagnostic.jsonl').read_text().splitlines()));missing=sum(not (HERE/'primary/judgments'/('anonymous__'+r['question_id']+'.json')).exists() for r in req);status('offline_repair_grading',requests=len(req),missing=missing)
  if missing==0:break
  if terminal_failure(jobs['grading']):raise RuntimeError('Repair grading failed')
  route_own([jobs['grading']]);time.sleep(25)
 run('build')
 if 'training' not in jobs:
  jobs['training']={}
  for f in F:
   while True:
    j=submit('train.sbatch',['--export=ALL,FAMILY='+f])
    if j:break
    time.sleep(25)
   jobs['training'][f]=j
  (HERE/'JOBS.json').write_text(json.dumps(jobs,indent=2)+'\n')
 while True:
  counts={f:len(list((HERE/'calibration'/f).glob('*.json'))) for f in F};status('augmented_policy_training',calibration_counts=counts)
  if all(n==86 for n in counts.values()):break
  for j in jobs['training'].values():
   if terminal_failure(j):raise RuntimeError('Policy training failed '+j)
  route_own(list(jobs['training'].values()));time.sleep(25)
 run('calibrate');ready=json.loads((HERE/'frozen/READY.json').read_text());status('calibration_complete',all_models_forecast_promising=ready['all_models_forecast_promising'],selection=ready['models']);print('Fresh native confirmation remains untouched; require measured calibration first.',flush=True)
if __name__=='__main__':main()
