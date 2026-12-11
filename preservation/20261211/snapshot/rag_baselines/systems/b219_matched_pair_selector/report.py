"""Matched-pool calibration only; never opens confirmation."""
import json,time
import numpy as np
from systems.b219_matched_pair_selector.data import ROOT,HERE,BANK
KEYS=["correct","factually_correct","complete"]
from systems.b156_native_source_clean_policy.native import atomic
from systems.b201_decision_value.train import labels

def main():
 while not all(len(list((HERE/'calibration'/f/v).glob('*.json')))==128 for f in ['q3','q35'] for v in ['uniform','balanced']):time.sleep(20)
 out={}
 for family in ['q3','q35']:
  trials={}
  for variant in ['uniform','balanced']:
   paths=sorted((HERE/'calibration'/family/variant).glob('*.json'));rows=[json.loads(p.read_text()) for p in paths];states=[json.loads((BANK/'states/calibration'/family/p.name).read_text()) for p in paths];g=labels(BANK,'calibration',family,states);j=g[:,0];ref=g[:,1];floor=np.maximum(j.sum(0),ref.sum(0))-.01*len(rows);results={}
   for policy in ['public','adapter']:
    scores=np.array([r['policies'][policy]['score'] for r in rows]);eligible=np.array([not r['identical_guard'] for r in rows]);options=[]
    def outcome(tau):
     use=(scores>tau)&eligible;v=np.where(use[:,None],ref,j);repair=(ref[:,0]==1)&(j[:,0]==0);harm=(ref[:,0]==0)&(j[:,0]==1)
     return dict(threshold=float(tau),choose_refinement=int(use.sum()),percent=dict(zip(KEYS,(100*v.mean(0)).tolist())),delta_vs_joint_counts=(v-j).sum(0).tolist(),delta_vs_reference_counts=(v-ref).sum(0).tolist(),strict_repairs_available=int(repair.sum()),strict_repairs_retained=int((repair&use).sum()),strict_harms_available=int(harm.sum()),strict_harms_accepted=int((harm&use).sum()),passes_quality_floor=bool((v.sum(0)>=floor).all()),no_metric_loss_vs_joint=bool(((v-j).sum(0)>=0).all()))
    u=np.unique(scores)
    for tau in [1e30,-1e30,*((u[:-1]+u[1:])/2).tolist()]:
     v=outcome(tau)
     if v['passes_quality_floor'] and v['no_metric_loss_vs_joint']:options.append(v)
    best=max(options,key=lambda v:(v['delta_vs_joint_counts'][0],sum(v['delta_vs_joint_counts']),-v['choose_refinement'])) if options else None
    results[policy]=dict(default=outcome(0.),calibrated=best,mean_score_gpu_seconds=float(np.mean([r['policies'][policy]['gpu_seconds'] for r in rows])))
   trials[variant]=results
  out[family]=trials
 atomic(HERE/'RESULTS.json',dict(families=out,confirmation_used=False,online_teacher=False,calibration_only=True,actual_pipeline_cost_not_measured=True,verified_success=False))
if __name__=='__main__':main()
