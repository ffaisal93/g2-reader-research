import json,time
import numpy as np
from systems.b211_discrete_preserving_readout.run import HERE,BUDGET,ROOT
from systems.b156_native_source_clean_policy.native import atomic
KEYS=['correct','factually_correct','complete']
def main():
 while not all(len(list((HERE/'records'/f).glob('*.json')))==128 for f in ['q3','q35']):time.sleep(25)
 m=json.loads((BUDGET/'teacher/MAP.json').read_text());out={}
 for f in ['q3','q35']:
  rows=[json.loads(p.read_text()) for p in (HERE/'records'/f).glob('*.json')];g={a:[] for a in ['joint','reference','selected','discrete']}
  for r in rows:
   for arm in g:
    target=('selected' if r['choose_refinement'] else 'joint') if arm=='discrete' else arm
    v=json.loads((BUDGET/'teacher/primary'/(m[f+'::'+target+'::'+r['id']]+'.json')).read_text())['judge'];g[arm].append([int(v[k]) for k in KEYS])
  scores={a:np.asarray(v) for a,v in g.items()};out[f]=dict(percent={a:dict(zip(KEYS,(100*v.mean(0)).tolist())) for a,v in scores.items()},choose_refinement=sum(r['choose_refinement'] for r in rows),identical_guard=sum(r['identical_guard'] for r in rows),delta_vs_joint_pp=dict(zip(KEYS,(100*(scores['discrete']-scores['joint']).mean(0)).tolist())),delta_vs_reference_pp=dict(zip(KEYS,(100*(scores['discrete']-scores['reference']).mean(0)).tolist())),mean_collection_comparator_gpu_seconds=float(np.mean([r['prefill_gpu_seconds'] for r in rows])),passes_point_quality_floor=bool((scores['discrete'].sum(0)>=np.maximum(scores['joint'].sum(0),scores['reference'].sum(0))-.01*len(rows)).all()))
 atomic(HERE/'RESULTS.json',dict(families=out,calibration_only=True,confirmation_used=False,actual_pipeline_cost_not_measured=True,verified_success=False))
if __name__=='__main__':main()
