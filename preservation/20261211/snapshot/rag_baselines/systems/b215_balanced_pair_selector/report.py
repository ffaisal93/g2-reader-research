"""CAL-only selector utility, repair recall and rejection of harmful refinements."""
import json,time
import numpy as np
from systems.b215_balanced_pair_selector.data import HERE,ROOT,KEYS
from systems.b156_native_source_clean_policy.native import atomic

def main():
 while not all(len(list((HERE/'calibration'/f/v/p).glob('*.json')))==128 for f in ['q3','q35'] for v in ['uniform','balanced'] for p in ['full','cheap']):time.sleep(25)
 base=ROOT/'experiments/b209_calibrated_page_budget';mapping=json.loads((base/'teacher/MAP.json').read_text());out={}
 for family in ['q3','q35']:
  trials={}
  for variant in ['uniform','balanced']:
   for pool in ['full','cheap']:
    rows=[json.loads(p.read_text()) for p in sorted((HERE/'calibration'/family/variant/pool).glob('*.json'))];grades={}
    for arm in ['joint','reference','selected']:
     grades[arm]=np.array([[int(json.loads((base/'teacher/primary'/(mapping[family+'::'+arm+'::'+r['id']]+'.json')).read_text())['judge'][k]) for k in KEYS] for r in rows])
    j=grades['joint'];f=grades['reference' if pool=='full' else 'selected'];goldfloor=np.maximum(j.sum(0),grades['reference'].sum(0))-.01*len(rows);results={}
    for policy in ['public','adapter']:
     scores=np.array([r['policies'][policy]['score'] for r in rows]);eligible=np.array([not r['identical_guard'] for r in rows]);options=[]
     def outcome(tau):
      use=(scores>tau)&eligible;v=np.where(use[:,None],f,j);repair=(f[:,0]==1)&(j[:,0]==0);harm=(f[:,0]==0)&(j[:,0]==1)
      return dict(threshold=float(tau),choose_refinement=int(use.sum()),percent=dict(zip(KEYS,(100*v.mean(0)).tolist())),delta_vs_joint_counts=(v-j).sum(0).tolist(),delta_vs_strong_reference_counts=(v-grades['reference']).sum(0).tolist(),strict_repairs_available=int(repair.sum()),strict_repairs_retained=int((repair&use).sum()),strict_harms_available=int(harm.sum()),strict_harms_accepted=int((harm&use).sum()),passes_quality_floor=bool((v.sum(0)>=goldfloor).all()),no_metric_loss_vs_joint=bool(((v-j).sum(0)>=0).all()))
     unique=np.unique(scores)
     for tau in [1e30,-1e30,*((unique[:-1]+unique[1:])/2).tolist()]:
      v=outcome(tau)
      if v['passes_quality_floor'] and v['no_metric_loss_vs_joint']:options.append(v)
     best=max(options,key=lambda v:(v['delta_vs_joint_counts'][0],sum(v['delta_vs_joint_counts']),-v['choose_refinement'])) if options else None
     results[policy]=dict(default=outcome(0.),calibrated=best,calibration_selected_thresholds_optimistic_development_only=True,mean_collection_gpu_seconds=float(np.mean([r['policies'][policy]['gpu_seconds'] for r in rows])))
    trials[variant+'::'+pool]=results
  out[family]=trials
 atomic(HERE/'RESULTS.json',dict(families=out,confirmation_used=False,online_teacher=False,calibration_only=True,actual_pipeline_cost_not_measured=True,not_verified_success=True))
if __name__=='__main__':main()
