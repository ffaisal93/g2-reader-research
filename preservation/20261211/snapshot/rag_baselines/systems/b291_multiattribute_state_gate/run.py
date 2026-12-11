"""Separate correctness/factuality/completeness signals from existing states.

No extra model runs: source-containing J states and its final solver prefill.
This is an internal development hypothesis, not fresh confirmation.
"""
import hashlib,json
import numpy as np
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b290_solver_prefill_adequacy.learn import metadata,HERE as PREFILL,BANK
HERE=ROOT/'experiments/b291_multiattribute_state_gate'

def main():
    rows=read(PREFILL/'INPUTS.jsonl');fit=np.asarray([r['head_split']=='fit' for r in rows]);valid=~fit;mapping=json.loads((BANK/'teacher/MAP.json').read_text());am=json.loads((ROOT/'experiments/b286_representative_training_actors/teacher/MAP.json').read_text());result={}
    def quality(folder,uid):
        g=json.loads((folder/'teacher/primary'/(uid+'.json')).read_text())['judge'];return [int(g[k]) for k in ['correct','factually_correct','complete']]
    for family in ['q3','q35']:
        root=[];late=[];meta=[];j=[];r=[];t=[];prefill=[];solve=[];prefix=[]
        for row in rows:
            stem=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';p=BANK/'states/fit'/family/stem;v=json.loads(p.read_text());root.append(np.load(p.with_suffix('.npz'))['hidden'].astype(float));f=PREFILL/'features'/family/stem;late.append(np.load(f.with_suffix('.npz'))['hidden'].astype(float));meta.append(metadata(row,v['joint_answer'],v['stages']['ground']['answer']));j.append(quality(BANK,mapping['fit::'+family+'::joint::'+row['id']]));r.append(quality(BANK,mapping['fit::'+family+'::full::'+row['id']]));t.append(quality(ROOT/'experiments/b286_representative_training_actors',am[family+'::text::'+row['id']]));prefill.append(json.loads(f.read_text())['prefill_generation']['generation_gpu_seconds']);solve.append(v['stages']['solve']['generation_gpu_seconds']);prefix.append(v['generation']['generation_gpu_seconds']+sum(v['stages'][k]['generation_gpu_seconds'] for k in ['search','locate','ground']))
        root=np.asarray(root);late=np.asarray(late);meta=np.asarray(meta);j=np.asarray(j);r=np.asarray(r);t=np.asarray(t);prefill=np.asarray(prefill);solve=np.asarray(solve);prefix=np.asarray(prefix);mean=meta[fit].mean(0);std=np.maximum(meta[fit].std(0),1e-6);blocks=list(np.split(root,3,axis=1))+[late,(meta-mean)/std];scales=[max(1e-8,float(np.sqrt(np.square(b[fit]).sum(1).mean()))) for b in blocks];x=np.concatenate([b/s for b,s in zip(blocks,scales)]+[np.ones((len(rows),1))],1);xf=x[fit];coef=xf.T@np.linalg.solve(xf@xf.T+np.eye(int(fit.sum())),j[fit].astype(float));p=np.clip(x@coef,0,1);score=p.min(1);target=np.maximum.reduce([j[valid].sum(0),r[valid].sum(0),t[valid].sum(0)]);profiles=[]
        for tau in [0,.25,.5,.75,1,float('inf')]:
            keep=score>tau;policy=np.where(keep[:,None],j,r);count=policy[valid].sum(0);cost=prefix+solve if tau>=1 else prefix+prefill+(~keep)*solve;profiles.append(dict(threshold=tau,exits=int(keep[valid].sum()),counts=count.tolist(),feasible=bool(np.all(count>=target)),joint_quality_dominates=bool(np.all(j[valid].sum(0)>=count)),forecast_gpu_seconds=float(cost[valid].sum())))
        options=[p for p in profiles if p['feasible'] and not p['joint_quality_dominates'] and 0<p['exits']<int(valid.sum()) and p['forecast_gpu_seconds']<float((prefix+solve)[valid].sum())];chosen=max(options,key=lambda p:(sum(p['counts']),-p['forecast_gpu_seconds'])) if options else None;folder=HERE/family;folder.mkdir(parents=True,exist_ok=True);np.savez(folder/'weights.npz',coefficients=coef,scales=np.asarray(scales),metadata_mean=mean,metadata_std=std);write(folder/'SCORES.jsonl',[dict(id=row['id'],split=row['head_split'],predicted_quality=p[i].tolist(),keep_score=float(score[i])) for i,row in enumerate(rows)]);result[family]=dict(train=int(fit.sum()),validation=int(valid.sum()),joint_counts=j[valid].sum(0).tolist(),full_counts=r[valid].sum(0).tolist(),text_counts=t[valid].sum(0).tolist(),profiles=profiles,chosen=chosen,requires_source_audit_and_actual_cost=True)
    atomic(HERE/'RESULTS.json',dict(models=result,common_preliminary_profile_exists=all(v['chosen'] is not None for v in result.values()),primary_only_supervision=True,no_new_model_calls=True,shared_multiattribute_training_rule=True,root_hidden_observer_overhead_not_measured=True,not_a_fresh_or_quality_cost_success=True));print(json.dumps(result))

if __name__=='__main__':main()
