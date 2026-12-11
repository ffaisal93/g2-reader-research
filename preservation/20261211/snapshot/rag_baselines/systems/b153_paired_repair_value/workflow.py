"""Wait for this controlled training ablation and calibrate; no confirmation jobs."""
import json,subprocess,time
from pathlib import Path
from systems.b152_repair_coverage.workflow import route_own,terminal_failure,PY,ROOT
HERE=ROOT/'experiments/b153_paired_repair_value'
def main():
 jobs=json.loads((HERE/'JOBS.json').read_text())['training']
 while True:
  counts={f:len(list((HERE/'calibration'/f).glob('*.json'))) for f in jobs};v={'phase':'paired_training','counts':counts,'new_evaluation_used':False,'success_demonstrated':False,'time':time.time()};(HERE/'STATUS.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v),flush=True)
  if all(n==86 for n in counts.values()):break
  for j in jobs.values():
   if terminal_failure(j):raise RuntimeError('Training job failed '+j)
  route_own(list(jobs.values()));time.sleep(25)
 subprocess.run([PY,'-m','systems.b153_paired_repair_value.calibrate'],cwd=ROOT,check=True)
 subprocess.run([PY,'-m','systems.b152_repair_coverage.aggregate_threshold_control','--experiment','b153_paired_repair_value'],cwd=ROOT,check=True,stdout=(HERE/'aggregate_control.log').open('w'))
 print('Calibration complete; no native confirmation launched.',flush=True)
if __name__=='__main__':main()
