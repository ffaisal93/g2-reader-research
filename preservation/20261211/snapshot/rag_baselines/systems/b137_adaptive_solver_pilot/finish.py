"""Wait on tracked jobs, fit before fresh-outcome audit, and retain failures."""
import os,sys,json,time,subprocess
from pathlib import Path
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b137_adaptive_solver_pilot'
def main():
 deadline=time.time()+172800
 while time.time()<deadline:
  workflow=EXP/'WORKFLOW_STATE.json'
  if workflow.exists() and json.loads(workflow.read_text()).get('status')=='needs_attention':raise RuntimeError('Inference workflow needs attention; inspect WORKFLOW_STATE.json')
  counts={f:{a:len(list((EXP/'evaluation'/f/a/'judgments').glob('*.json'))) for a in ['direct','preserve','evidence_first','conservative','unanchored','adaptive']} for f in ['q3','q35','gemma4_e4b']}
  embeddings=sum((EXP/f'data/embeddings_{i}.npz').exists() for i in range(8));(EXP/'PROGRESS.json').write_text(json.dumps({'counts':counts,'embedding_shards':embeddings,'updated':time.time()},indent=2)+'\n')
  if embeddings==8 and all(n==224 for row in counts.values() for n in row.values()):
   env=dict(os.environ,PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
   with (EXP/'logs/learn.log').open('w') as log:subprocess.run([sys.executable,'-c','from systems.b137_adaptive_solver_pilot.learn import main; main()'],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
   with (EXP/'logs/report.log').open('w') as log:subprocess.run([sys.executable,'-c','from systems.b137_adaptive_solver_pilot.report import main; main()'],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
   print('Fresh confirmation results complete; no deployment or benchmark table modified.',flush=True);return
  print(json.dumps({'counts':counts,'embeddings':embeddings}),flush=True);time.sleep(30)
 raise RuntimeError('Timed out waiting for generation/judging/features. Inspect tracked job logs.')
if __name__=='__main__':main()
