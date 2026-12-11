"""Respect job quota; measured calibration must pass before frozen confirmation."""
import fcntl,json,subprocess,time
from pathlib import Path
from systems.b152_repair_coverage.workflow import route_own,terminal_failure,PY,ROOT
HERE=ROOT/'experiments/b154_validation_continuation';F=['q3','q35','gemma4_e4b']
def status(phase,**kw):
 v=dict(phase=phase,success_demonstrated=False,time=time.time());v.update(kw);(HERE/'STATUS.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v),flush=True)
def run(module,*args):subprocess.run([PY,'-m','systems.b154_validation_continuation.'+module,*args],cwd=ROOT,check=True)
def submit(script,count):
 while True:
  with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX);n=len(subprocess.check_output(['squeue','-rh','-u','faisalf','-o','%i']).decode().splitlines())
   if n+count<=20:return subprocess.check_output(['sbatch','--parsable',str(HERE/'frontier'/script)]).decode().strip().split(';')[0]
  time.sleep(25)
def wait_timing(stage,n,jobs,job):
 while True:
  counts={f:len(list((HERE/stage/'timing'/f).glob('*.json'))) for f in F};status(stage,counts=counts,required=n,new_confirmation_started=stage=='confirmation')
  if all(v==n for v in counts.values()):return
  if terminal_failure(job):raise RuntimeError('Incomplete timing job failed '+job+'; inspect and resume only missing questions')
  if stage=='calibration_serving' and 'calibration_grading' not in jobs and sum(counts.values())>=100:
   total=len(subprocess.check_output(['squeue','-rh','-u','faisalf','-o','%i']).decode().splitlines())
   if total+2<=20:
    jobs['calibration_grading']=submit('judge.sbatch',2);(HERE/'JOBS.json').write_text(json.dumps(jobs,indent=2)+'\n');print('Warm offline graders overlap remaining calibration; clients wait for immutable READY.',flush=True)
  route_own([job]+([jobs['calibration_grading']] if stage=='calibration_serving' and 'calibration_grading' in jobs else []));time.sleep(25)
def main():
 path=HERE/'JOBS.json';jobs=json.loads(path.read_text());wait_timing('calibration_serving',86,jobs,jobs['calibration_array']);run('serving_report','--prepare');ready=json.loads((HERE/'serving_primary/READY.json').read_text())
 if ready['missing']:
  if 'calibration_grading' not in jobs:jobs['calibration_grading']=submit('judge.sbatch',2);path.write_text(json.dumps(jobs,indent=2)+'\n')
  while True:
   missing=sum(not (HERE/'serving_primary/judgments'/('anonymous__'+uid+'.json')).exists() for uid in ready['missing']);status('calibration_grading',missing=missing,new_confirmation_started=False)
   if not missing:break
   if terminal_failure(jobs['calibration_grading']):raise RuntimeError('Calibration grading failed')
   route_own([jobs['calibration_grading']]);time.sleep(25)
 run('serving_report');cal=json.loads((HERE/'calibration_serving/RESULTS.json').read_text())
 if not cal['all_models_measured_calibration_promising']:
  status('measured_calibration_inconclusive',models=cal['models'],new_confirmation_started=False);return
 if not (HERE/'frozen/FINAL_FREEZE.json').exists():run('freeze')
 if 'confirmation_array' not in jobs:jobs['confirmation_array']=submit('confirmation.sbatch',20);path.write_text(json.dumps(jobs,indent=2)+'\n')
 wait_timing('confirmation',200,jobs,jobs['confirmation_array']);run('grade');run('paired','--prepare');pair_ids=[r['id'] for r in map(json.loads,(HERE/'confirmation/paired/REQUESTS.jsonl').read_text().splitlines())]
 if 'confirmation_grading' not in jobs:jobs['confirmation_grading']=submit('confirmation_judge.sbatch',4);path.write_text(json.dumps(jobs,indent=2)+'\n')
 while True:
  m=json.loads((HERE/'confirmation/canonical/MANIFEST.json').read_text());p={'missing':pair_ids};missing=sum(not (HERE/'confirmation/canonical/judgments'/('anonymous__'+uid+'.json')).exists() for uid in m['missing']);pairs=sum(not (HERE/'confirmation/paired/judgments'/(uid+'.json')).exists() for uid in p['missing']);status('confirmation_grading',missing_primary=missing,missing_paired=pairs,new_confirmation_started=True)
  if missing==pairs==0:break
  if terminal_failure(jobs['confirmation_grading']):raise RuntimeError('Confirmation grading failed')
  route_own([jobs['confirmation_grading']]);time.sleep(25)
 run('report');run('paired','--report');primary=json.loads((HERE/'confirmation/RESULTS.json').read_text());paired=json.loads((HERE/'confirmation/paired/RESULTS.json').read_text());dominated={f:[name for name in ['direct_512','text_512','fusion_control'] if row['methods'][name]['gpu_seconds']<row['methods']['adaptive']['gpu_seconds'] and all(row['methods'][name][k]>=row['methods']['adaptive'][k] for k in ['strict','factual','complete'])] for f,row in primary['models'].items()};passed=primary['all_model_point_targets_met'] and all(v['point_quality_within_1pp'] for v in paired['models'].values()) and not any(dominated.values());status('confirmation_complete',primary_point_targets=primary['all_model_point_targets_met'],paired_quality_target=all(v['point_quality_within_1pp'] for v in paired['models'].values()),success_demonstrated=passed,dominating_cheap_controls=dominated,population_noninferiority_proven=False)
if __name__=='__main__':main()
