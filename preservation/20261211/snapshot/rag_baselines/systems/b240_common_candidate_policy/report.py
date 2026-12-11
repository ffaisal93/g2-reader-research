"""Development-only common policy calibration; never reads confirmation answers."""
import json,math,time
import numpy as np
from systems.b240_common_candidate_policy.run import ROOT,HERE,PROFILES
from systems.b156_native_source_clean_policy.native import atomic
KEYS=['correct','factually_correct','complete']
def main():
 teacher=ROOT/'experiments/b242_compact_location_calibration/teacher';budget=ROOT/'experiments/b209_calibrated_page_budget';m=json.loads((teacher/'MAP.json').read_text());bm=json.loads((budget/'teacher/MAP.json').read_text());out={}
 def grade(store,uid):return [int(json.loads((store/'primary'/(uid+'.json')).read_text())['judge'][k]) for k in KEYS]
 for f in ['q3','q35']:
  rows=[json.loads(p.read_text()) for p in sorted((HERE/'records'/f).glob('*.json'))];assert len(rows)==128
  j=np.array([grade(teacher,m[f+'::joint::'+r['id']]) for r in rows]);ref=np.array([grade(teacher,m[f+'::focused::'+r['id']]) for r in rows]);table=[]
  for profile in PROFILES:
   target={'identity_focus':'identity','compact_focus':'compact'}.get(profile);b=np.array([grade(teacher,m[f+'::'+target+'::'+r['id']]) if target else grade(budget/'teacher',bm[f+'::selected::'+r['id']]) for r in rows]);scores=np.array([r['profiles'][profile]['score'] for r in rows]);same=np.array([r['profiles'][profile]['identical_guard'] for r in rows]);values=np.unique(scores[~same]);thresholds=[-math.inf]+[((a+b)/2) for a,b in zip(values[:-1],values[1:])]+[math.inf]
   candidates=[]
   for t in thresholds:
    use=(scores>t)&~same;v=np.where(use[:,None],b,j);counts=v.sum(0);floor=np.maximum(j.sum(0),ref.sum(0)-.01*len(rows));qualified=bool((counts>=floor).all() and (counts>j.sum(0)).any());candidates.append(dict(threshold='always_candidate' if t==-math.inf else 'always_draft' if t==math.inf else float(t),refinement_count=int(use.sum()),percent=dict(zip(KEYS,(100*v.mean(0)).tolist())),counts=counts.tolist(),quality_qualified=qualified,mean_comparator_gpu_seconds=0. if math.isinf(t) else float(np.mean([r['profiles'][profile]['prefill_gpu_seconds'] for r in rows])),delta_vs_joint_counts=(v-j).sum(0).tolist(),delta_vs_reference_counts=(v-ref).sum(0).tolist()))
   qualified=[c for c in candidates if c['quality_qualified']];best=max(qualified,key=lambda c:(c['counts'][0],sum(c['counts']),-c['refinement_count'])) if qualified else None
   table.append(dict(profile=profile,candidate_percent=dict(zip(KEYS,(100*b.mean(0)).tolist())),best_quality_qualified=best,thresholds_tested=len(candidates)))
  eligible=[p for p in table if p['best_quality_qualified']];selected=max(eligible,key=lambda p:(p['best_quality_qualified']['counts'][0],sum(p['best_quality_qualified']['counts']),-p['best_quality_qualified']['refinement_count'])) if eligible else None
  out[f]=dict(joint_percent=dict(zip(KEYS,(100*j.mean(0)).tolist())),reference_percent=dict(zip(KEYS,(100*ref.mean(0)).tolist())),profiles=table,development_candidate=selected)
 atomic(HERE/'RESULTS.json',dict(families=out,calibration_only=True,confirmation_used=False,cost_not_validated_for_new_profiles=True,verified_success=False,selection='Same profile/threshold search and three-metric quality constraints for both backbones. Constant policies compile away unused calls; finite thresholds require actual runtime costs. Development selection is not independent confirmation.'))
if __name__=='__main__':main()
