"""Bounded lightweight coordinator; fixed fit jobs checkpoint independently."""
import json,time
from pathlib import Path

def main():
 root=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b309_all_expert_source_critic');deadline=time.time()+7200;last=None
 while time.time()<deadline:
  counts={f:len(list((root/'features'/f).glob('*.json'))) for f in ['q3','q35','gemma4_e4b']}
  if counts!=last:print(json.dumps(dict(waiting_for_frozen_features=counts)),flush=True);last=counts
  if all(v==432 for v in counts.values()):
   from systems.b311_all_expert_role_readouts.run import main as run
   run();return
  state=json.loads((root/'STATE.json').read_text())
  if 'error' in state.get('phase','') or 'failure' in state.get('phase',''):raise RuntimeError(state)
  time.sleep(10)
 raise TimeoutError('Fixed fit/source features incomplete after two hours; inspect jobs.')
if __name__=='__main__':main()
