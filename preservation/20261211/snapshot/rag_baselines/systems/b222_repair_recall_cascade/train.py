"""Recall-first, precision-later development screen. No confirmation access."""
import json,time
import numpy as np,joblib
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
from systems.b213_same_pass_page_attention.train import load as prefill
from systems.b191_joint_first_value.train import loadx
from systems.b201_decision_value.train import labels
from systems.b156_native_source_clean_policy.native import atomic
from systems.b219_matched_pair_selector.data import ROOT,BANK
HERE=ROOT/'experiments/b222_repair_recall_cascade';KEYS=['correct','factually_correct','complete']

def fit(x,y,learner,strength):
 scale=StandardScaler().fit(x);z=scale.transform(x)
 if learner=='ridge':model=Ridge(alpha=strength).fit(z,y)
 else:model=LogisticRegression(C=strength,class_weight='balanced',solver='liblinear',max_iter=500,random_state=222).fit(z,(y.sum(1)>0).astype(int))
 return dict(scale=scale,model=model,learner=learner)
def predict(b,x):
 z=b['scale'].transform(x)
 return b['model'].predict(z).mean(1) if b['learner']=='ridge' else b['model'].predict_proba(z)[:,1]
def main():
 atomic(HERE/'PROTOCOL.json',dict(created_unix=time.time(),training_targets='Potential positive per-metric benefit of actual generated refinement: max(refinement_grade-joint_grade,0). Gold and grades are offline targets only.',features='Same-pass first-prefill attention/state/retrieval; or uncertainty/support from completed joint draft. No extra language-model call.',selection='FIT paper-grouped average precision for any potential repair selects early head. CAL fixes late-selector policy and threshold, then early threshold to retain at least90% of helpful late switches while preserving each metric within1pp and no loss vs joint. Cost forecasts are conservative serial continuation, not hardware measurements.',confirmation_used=False,online_teacher=False))
 while not (ROOT/'experiments/b219_matched_pair_selector/RESULTS.json').exists():time.sleep(20)
 late_summary=json.loads((ROOT/'experiments/b219_matched_pair_selector/RESULTS.json').read_text());results={}
 for family in ['q3','q35']:
  paths,rows,_,_,arrays=prefill('fit',family);cp,cr,_,_,cx=prefill('calibration',family)
  records=[json.loads((BANK/'states/fit'/family/p.name).read_text()) for p in paths];cstates=[json.loads((BANK/'states/calibration'/family/p.name).read_text()) for p in cp];g=labels(BANK,'fit',family,records);cg=labels(BANK,'calibration',family,cstates);y=np.maximum(g[:,1]-g[:,0],0);target=(y.sum(1)>0);groups=[r['source_group_id'] for r in rows]
  for kind in ['uncertainty','support']:
   arrays[kind]=loadx([ROOT/'experiments/b191_joint_first_value/states/fit'/family/p.name for p in paths],kind);cx[kind]=loadx([ROOT/'experiments/b191_joint_first_value/states/calibration'/family/p.name for p in cp],kind)
  trials=[]
  for kind,x in arrays.items():
   for learner,strengths in [('ridge',[100.,1000.,10000.]),('logistic',[.001,.01,.1])]:
    for strength in strengths:
     scores=np.zeros(len(x))
     for tr,va in GroupKFold(5).split(x,groups=groups):scores[va]=predict(fit(x[tr],y[tr],learner,strength),x[va])
     trials.append(dict(kind=kind,learner=learner,strength=strength,fit_group_oof_average_precision=float(average_precision_score(target,scores))))
  best=max(trials,key=lambda r:r['fit_group_oof_average_precision']);bundle=fit(arrays[best['kind']],y,best['learner'],best['strength']);folder=HERE/family;folder.mkdir(parents=True,exist_ok=True);joblib.dump(bundle,folder/'early.joblib');early=predict(bundle,cx[best['kind']]);late=[]
  for variant in ['uniform','balanced']:
   rr=[json.loads((ROOT/'experiments/b219_matched_pair_selector/calibration'/family/variant/p.name).read_text()) for p in cp]
   for policy in ['public','adapter']:
    choice=late_summary['families'][family][variant][policy]['calibrated']
    if choice:
     scores=np.array([r['policies'][policy]['score'] for r in rr]);use=(scores>choice['threshold'])&np.array([not r['identical_guard'] for r in rr]);cost=np.array([r['policies'][policy]['gpu_seconds'] for r in rr]);wall=np.array([r['policies'][policy]['response_seconds'] for r in rr]);late.append(dict(name=variant+'::'+policy,use=use,cost=cost,wall=wall,summary=choice))
  if family=='q3':
   rr=[json.loads((ROOT/'experiments/b211_discrete_preserving_readout/records'/family/p.name).read_text()) for p in cp];use=np.array([r['score']>1.3125 and not r['identical_guard'] for r in rr]);v=np.where(use[:,None],cg[:,1],cg[:,0]);late.append(dict(name='public_no_ground',use=use,cost=np.array([r['prefill_gpu_seconds'] for r in rr]),wall=np.array([r['prefill_response_seconds'] for r in rr]),summary=dict(threshold=1.3125,delta_vs_joint_counts=(v-cg[:,0]).sum(0).tolist())))
  chosen=max(late,key=lambda r:(r['summary']['delta_vs_joint_counts'][0],sum(r['summary']['delta_vs_joint_counts']),-r['cost'].sum()));lu=chosen['use'];lv=np.where(lu[:,None],cg[:,1],cg[:,0]);helpful=lu&((cg[:,1]-cg[:,0]).sum(1)>0);jgpu=np.array([r['generation']['generation_gpu_seconds'] for r in cstates]);jwall=np.array([r['generation']['wall_seconds'] for r in cstates]);contgpu=np.array([sum(s['generation_gpu_seconds'] for s in r['continuation_trace']) for r in cstates]);contwall=np.array([sum(s['wall_seconds'] for s in r['continuation_trace']) for r in cstates]);strong=[json.loads((ROOT/'experiments/b194_joint_reuse_value/states/calibration'/family/p.name).read_text()) for p in cp];strongg=labels(ROOT/'experiments/b194_joint_reuse_value','calibration',family,strong);refgpu=np.array([r['generation']['generation_gpu_seconds']+sum(s['generation_gpu_seconds'] for s in r['continuation_trace']) for r in strong]);refwall=np.array([max(r['generation']['wall_seconds'],sum(s['wall_seconds'] for s in r['continuation_trace'][:3]))+r['continuation_trace'][3]['wall_seconds'] for r in strong]);floor=np.maximum.reduce([cg[:,0].sum(0),strongg[:,1].sum(0),lv.sum(0)])-.01*len(cr);opts=[];u=np.unique(early)
  for tau in [1e30,-1e30,*((u[:-1]+u[1:])/2).tolist()]:
   go=early>tau;use=go&lu;v=np.where(use[:,None],cg[:,1],cg[:,0]);gpu=jgpu*1.005+go*(contgpu+chosen['cost']);wall=jwall*1.005+go*(contwall+chosen['wall']);recall=float((go&helpful).sum()/max(1,helpful.sum()));delta=(v-cg[:,0]).sum(0)
   if recall>=.9 and (delta>=0).all() and (v.sum(0)>=floor).all() and gpu.sum()<=.95*refgpu.sum() and wall.sum()<=.95*refwall.sum():opts.append(dict(threshold=float(tau),continued=int(go.sum()),revisions_accepted=int(use.sum()),helpful_switch_recall=recall,delta_vs_joint_counts=delta.tolist(),quality_percent=dict(zip(KEYS,(100*v.mean(0)).tolist())),forecast_gpu_saving_percent=float(100*(1-gpu.sum()/refgpu.sum())),forecast_response_saving_percent=float(100*(1-wall.sum()/refwall.sum())),forecast_gpu_sum=float(gpu.sum())))
  gate=max(opts,key=lambda r:(r['delta_vs_joint_counts'][0],sum(r['delta_vs_joint_counts']),-r['forecast_gpu_sum'])) if opts else None
  results[family]=dict(selected_head=best,trials=trials,late_policy=chosen['name'],late_threshold=chosen['summary']['threshold'],late_quality_percent=dict(zip(KEYS,(100*lv.mean(0)).tolist())),helpful_late_switches=int(helpful.sum()),calibration=gate,actual_cost_not_measured=True);np.savez_compressed(folder/'CAL.npz',ids=np.array([r['id'] for r in cr]),early_score=early,late_use=lu,grades=cg);atomic(folder/'RESULTS.json',results[family]);print(json.dumps(dict(family=family,result=results[family])),flush=True)
 atomic(HERE/'RESULTS.json',dict(families=results,confirmation_used=False,forecast_only=True,verified_success=False))
if __name__=='__main__':main()
