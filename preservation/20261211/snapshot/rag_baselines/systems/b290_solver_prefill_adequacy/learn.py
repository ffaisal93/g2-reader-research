"""Absolute draft adequacy from the unchanged final solver's prefill.

Fixed ridge recipe. Native TRAIN/validation only. Timing here is a conservative
component forecast, never an actual conditional serving result.
"""
import hashlib,json,re
import numpy as np
from sklearn.metrics import roc_auc_score
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b290_solver_prefill_adequacy.collect import HERE,BANK
from systems.b287_adequacy_cascade.train import observable_features

def metadata(row,draft,ground):
    words=lambda s:set(re.findall(r'\w+',s.lower()));nums=lambda s:set(re.findall(r'(?<!\w)[+-]?\d+(?:[,.]\d+)*(?:%)?',s));a,b=words(draft),words(ground);n,m=nums(draft),nums(ground)
    return list(observable_features(row).values())+[np.log1p(len(draft)),np.log1p(len(ground)),len(a&b)/max(1,len(a)),len(n&m)/max(1,len(n)),len(n&m)/max(1,len(m)),float(bool(re.search(r'not found|not available|not provided|insufficient',ground,re.I)))]

def main():
    rows=read(HERE/'INPUTS.jsonl');fit=np.asarray([r['head_split']=='fit' for r in rows]);valid=~fit;mapping=json.loads((BANK/'teacher/MAP.json').read_text());am=json.loads((ROOT/'experiments/b286_representative_training_actors/teacher/MAP.json').read_text());results={}
    def quality(folder,uid):
        j=json.loads((folder/'teacher/primary'/(uid+'.json')).read_text())['judge'];return [int(j[k]) for k in ['correct','factually_correct','complete']]
    for family in ['q3','q35']:
        h=[];meta=[];joint=[];full=[];text=[];prefill=[];solve=[];rootcost=[];prefixcost=[];technical=0
        for r in rows:
            stem=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';v=json.loads((BANK/'states/fit'/family/stem).read_text());p=HERE/'features'/family/stem;f=json.loads(p.read_text());h.append(np.load(p.with_suffix('.npz'))['hidden'].astype(float));meta.append(metadata(r,v['joint_answer'],v['stages']['ground']['answer']));joint.append(quality(BANK,mapping['fit::'+family+'::joint::'+r['id']]));full.append(quality(BANK,mapping['fit::'+family+'::full::'+r['id']]));text.append(quality(ROOT/'experiments/b286_representative_training_actors',am[family+'::text::'+r['id']]));prefill.append(f['prefill_generation']['generation_gpu_seconds']);solve.append(v['stages']['solve']['generation_gpu_seconds']);rootcost.append(v['generation']['generation_gpu_seconds']);prefixcost.append(v['generation']['generation_gpu_seconds']+sum(v['stages'][k]['generation_gpu_seconds'] for k in ['search','locate','ground']));technical+=int(bool(f['technical']))
        assert technical==8;h=np.asarray(h);meta=np.asarray(meta);joint=np.asarray(joint);full=np.asarray(full);text=np.asarray(text);y=np.all(joint,axis=1).astype(float);mean=meta[fit].mean(0);std=np.maximum(meta[fit].std(0),1e-6);blocks=[h,(meta-mean)/std];scales=[max(1e-8,float(np.sqrt(np.square(b[fit]).sum(1).mean()))) for b in blocks];x=np.concatenate([b/s for b,s in zip(blocks,scales)]+[np.ones((len(rows),1))],1);xf=x[fit];coef=xf.T@np.linalg.solve(xf@xf.T+np.eye(int(fit.sum())),y[fit]);prob=np.clip(x@coef,0,1);prefill=np.asarray(prefill);solve=np.asarray(solve);prefixcost=np.asarray(prefixcost);profiles=[];target=np.maximum.reduce([joint[valid].sum(0),full[valid].sum(0),text[valid].sum(0)])
        for tau in [0,.25,.5,.75,1,float('inf')]:
            keep=prob>tau;policy=np.where(keep[:,None],joint,full);counts=policy[valid].sum(0);feasible=bool(np.all(counts>=target));baseline=prefixcost+solve
            # Deliberately charge the full measured cap1 prefill on every
            # dynamic case, including non-exits where it is actually reused.
            cost=baseline if tau>=1 else prefixcost+prefill+(~keep)*solve
            profiles.append(dict(threshold=tau,exits=int(keep[valid].sum()),counts=counts.tolist(),feasible_all_fixed_quality_controls=feasible,forecast_gpu_seconds=float(cost[valid].sum()),joint_quality_dominates=bool(np.all(joint[valid].sum(0)>=counts))))
        candidates=[p for p in profiles if p['feasible_all_fixed_quality_controls']];chosen=min(candidates,key=lambda p:p['forecast_gpu_seconds']) if candidates else None;folder=HERE/'heads'/family;folder.mkdir(parents=True,exist_ok=True);np.savez(folder/'weights.npz',coefficients=coef,scales=np.asarray(scales),metadata_mean=mean,metadata_std=std);write(folder/'SCORES.jsonl',[dict(id=r['id'],split=r['head_split'],probability_adequate=float(prob[i]),primary_target=int(y[i])) for i,r in enumerate(rows)]);results[family]=dict(train=int(fit.sum()),validation=int(valid.sum()),validation_auc=float(roc_auc_score(y[valid],prob[valid])),joint_counts=joint[valid].sum(0).tolist(),full_counts=full[valid].sum(0).tolist(),text_counts=text[valid].sum(0).tolist(),target_counts=target.tolist(),profiles=profiles,chosen=chosen,forecast_baseline_gpu_seconds=float((prefixcost+solve)[valid].sum()),technical_bit_exact_cases=technical,preliminary_promising=bool(chosen and 0<chosen['exits']<int(valid.sum()) and not chosen['joint_quality_dominates'] and chosen['forecast_gpu_seconds']<float((prefixcost+solve)[valid].sum())))
    atomic(HERE/'RESULTS.json',dict(models=results,no_extra_critique_or_model_call_required_by_proposed_runtime=True,primary_only_supervision_source_audits_required=True,native_internal_validation_not_fresh_evaluation=True,actual_online_early_stop_and_warm_cost_not_tested=True,no_common_success_claim=True));print(json.dumps(results))

if __name__=='__main__':main()
