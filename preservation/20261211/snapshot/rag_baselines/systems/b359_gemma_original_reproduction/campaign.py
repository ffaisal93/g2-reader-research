"""One-node checkpointed reproduction; CPU coordination shares its GPU allocation."""
import subprocess,fcntl,traceback
from systems.b359_gemma_original_reproduction.common import *

PHASES=['train','features','postfit','smoke','full','grade']

def done(phase):
 if phase=='train':return (HERE/'training'/FAMILY/'TRAINING_COMPLETE.json').exists()
 if phase=='features':return all((HERE/'features'/stem(r)).exists() for r in critic_rows()) and all((HERE/'policy_features'/stem(r)).exists() for r in policy_rows())
 if phase=='postfit':return (HERE/'FROZEN.json').exists() or (HERE/'NO_SOURCE_POLICY.json').exists()
 if phase=='smoke':return (HERE/'technical/PARITY.json').exists() and all((HERE/'smoke'/FAMILY/stem(r)).exists() for r in read(BASE/'SMOKE_INPUTS.jsonl'))
 if phase=='full':return all((HERE/'full'/FAMILY/stem(r)).exists() for r in read(BASE/'INPUTS.jsonl')) and all((HERE/'timing'/FAMILY/stem(r)).exists() for r in read(BASE/'TIMING_INPUTS.jsonl'))
 if phase=='grade':return all((HERE/'teacher'/('BENCHMARK_COMPLETE_'+str(i)+'.json')).exists() for i in range(4))

def progress(phase):
 status=dict(phase=phase,job=os.environ.get('SLURM_JOB_ID'),completed_stages=[p for p in PHASES if done(p)],unix=time.time())
 atomic(BASE/'STATE.json',status)
 replay=json.loads((BASE/'REPLAY_AUDIT.json').read_text()) if (BASE/'REPLAY_AUDIT.json').exists() else {}
 audit=json.loads((BASE/'RETRAINING_AUDIT.json').read_text()) if (BASE/'RETRAINING_AUDIT.json').exists() else {}
 n=sum((HERE/'full'/FAMILY/stem(r)).exists() for r in read(BASE/'INPUTS.jsonl'))
 lines=['# Original Gemma reproduction','',f'Phase: **{phase}**. Full benchmark: **{n}/2,271**.','',
 'The original 234 fitting examples, saved J/T/R/F answers, teacher labels, 134 calibration questions, BM25@5 policy evidence and measured GPU-stage costs are frozen. No visual-only candidate is added. The checker is trained from scratch with the original seed, batches, epochs and optimizer. Calibration and route-tree rules remain unchanged.','',
 f"Saved-feature replay passed: **{replay.get('passed','pending')}**. Fresh-training comparison passed: **{audit.get('passed','pending')}**.",'',
 'Original target: adapted checker features; source threshold 0.0008212703617047674; selected-answer rank at most 0.2010834947108993 selects fusion, otherwise Check-and-Refine. New parameters are compared with the saved artifacts; discrepancies are reported rather than tuned away.','',
 'REPLAY_AUDIT.json records deterministic fitting parity. RETRAINING_AUDIT.json compares the freshly trained checker/readouts/tree. Final benchmark answers and timings use fresh execution; source-reference labels are unavailable online.']
 if (BASE/'RESULTS.json').exists():
  result=json.loads((BASE/'RESULTS.json').read_text())
  lines+=['','| Method | Original Avg3 | Reproduced Avg3 |','|---|---:|---:|']
  for method in ['check_refine','adaptive_refine']:
   lines.append('| '+method+f" | {result['original'][method]['avg3']:.4f} | {result['methods'][method]['avg3']:.4f} |")
 (BASE/'REPORT.md').write_text('\n'.join(lines)+'\n')

def reserve_successor(state):
 if state.get('next_job'):return
 with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  raw=subprocess.check_output(['squeue','-h','-r','-u','faisalf','-o','%P|%D'],text=True)
  used=sum(int(l.split('|')[1]) for l in raw.splitlines() if l and l.split('|')[0]!='service')
  if used>=25:return
  attempt=int(os.environ.get('REPRO_ATTEMPT','0'))+1
  assert attempt<=12,'Reproduction allocation retry limit'
  job=subprocess.check_output(['sbatch','--parsable','--dependency=afterany:'+os.environ['SLURM_JOB_ID'],
   '--export=ALL,REPRO_ATTEMPT='+str(attempt),str(BASE/'frontier/campaign.sbatch')],text=True).strip().split(';')[0]
  state['next_job']=job;atomic(BASE/'CHAIN.json',state)

def main():
 py=str(ROOT.parent/'multilingual_uncertainty/.venv/bin/python');state={}
 if (BASE/'RESULTS.json').exists() and json.loads((BASE/'RESULTS.json').read_text()).get('complete'):return
 reserve_successor(state)
 try:
  progress('saved_feature_replay')
  if not (BASE/'REPLAY_AUDIT.json').exists():
   env=os.environ.copy();env['GEMMA_REPRO_TRACK']='replay'
   subprocess.run([py,'-u','-B','-m','systems.b359_gemma_original_reproduction.replay'],env=env,check=True)
  assert json.loads((BASE/'REPLAY_AUDIT.json').read_text())['passed'],'Original fitted results do not reproduce'
  for i,phase in enumerate(PHASES):
   if done(phase):continue
   if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-180:break
   progress(phase)
   if phase=='postfit':
    from systems.b359_gemma_original_reproduction.postfit import main as postfit
    from systems.b359_gemma_original_reproduction.replay import compare
    postfit()
    if (HERE/'NO_SOURCE_POLICY.json').exists():raise AssertionError('Exact original Gemma data failed source calibration')
    compare()
   else:
    env=os.environ.copy();env['SLURM_ARRAY_TASK_ID']=str(i)
    subprocess.run([py,'-u','-B','-m','systems.b359_gemma_original_reproduction.launch'],env=env,check=True)
   if not done(phase):break
  if all(done(p) for p in PHASES):
   from systems.b359_gemma_original_reproduction.runtime import report
   result=report();result['replay']=json.loads((BASE/'REPLAY_AUDIT.json').read_text());result['retraining']=json.loads((BASE/'RETRAINING_AUDIT.json').read_text());result['original']=json.loads((BASE/'EXPECTED_ORIGINAL.json').read_text())['benchmark']
   atomic(BASE/'RESULTS.json',result);progress('complete')
   if state.get('next_job'):subprocess.run(['scancel',state['next_job']],check=False)
  else:progress('checkpointed_for_next_allocation')
 except Exception:
  atomic(BASE/'ERROR.json',dict(traceback=traceback.format_exc(),job=os.environ.get('SLURM_JOB_ID'),unix=time.time()))
  if state.get('next_job'):subprocess.run(['scancel',state['next_job']],check=False)
  raise
if __name__=='__main__':main()
