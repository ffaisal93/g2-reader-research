"""Small no-extra-call adequacy cascade; fixed training recipe per reader.

TRAIN/validation only. Collected per-stage timings are forecasts, not a matched
conditional serving benchmark. No claim of full planning-baseline superiority.
"""
import argparse,hashlib,json
import numpy as np
from sklearn.tree import DecisionTreeRegressor,export_text
from sklearn.metrics import roc_auc_score
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b287_adequacy_cascade.prepare import HERE,SOURCE
from systems.b285_extraction_conditioned_router.run import features
FAMILIES=['q3','q35','gemma4_e4b']

def observable_features(row):
    # The known-chart curriculum has one image; native retrieval has five.
    # Do not let that curriculum packaging or an extractor name be a router.
    return {k:v for k,v in features(row).items() if k not in ['pages','chunks','fallback_fraction']}

def main(families=None):
    inputs={r['id']:r for r in read(SOURCE/'INPUTS.jsonl')};split={r['id']:r['split'] for r in read(HERE/'SPLIT.jsonl')};rows=[r for r in inputs.values() if split[r['id']]!='purged_source_overlap'];fit=np.asarray([split[r['id']]=='fit' for r in rows]);valid=~fit;mapping=json.loads((SOURCE/'teacher/MAP.json').read_text());sm=json.loads((SOURCE/'teacher/SUPPORT_MAP.json').read_text());result={}
    previous=json.loads((HERE/'RESULTS.json').read_text())['models'] if (HERE/'RESULTS.json').exists() else {};result.update(previous)
    for family in families or FAMILIES:
        h=[];u=[];source=[];labels=[];j=[];t=[];tcost=[];jcost=[]
        for r in rows:
            stem=hashlib.sha256(r['id'].encode()).hexdigest();path=SOURCE/'records'/family/(stem+'.json');v=json.loads(path.read_text());npz=path.with_suffix('.npz');assert v['complete'] and hashlib.sha256(npz.read_bytes()).hexdigest()==v['text_features_sha256']
            with np.load(npz) as a:h.append(a['hidden'].astype('float64'));u.append(a['uncertainty'].astype('float64'))
            source.append(list(observable_features(r).values()));q={arm:[int((g:=json.loads((SOURCE/'teacher/primary'/(mapping[family+'::'+arm+'::'+r['id']]+'.json')).read_text())['judge'])[k]) for k in ['correct','factually_correct','complete']] for arm in ['joint','text']};support=json.loads((SOURCE/'teacher/support'/(sm[family+'::'+r['id']]+'.json')).read_text());labels.append(int(all(q['text']) and support['supported']));j.append(q['joint']);t.append(q['text']);tcost.append(v['arms']['text']['generation_gpu_seconds']+v['arms']['text'].get('feature_gpu_seconds',0.));jcost.append(v['arms']['joint']['generation_gpu_seconds'])
        h=np.asarray(h);u=np.asarray(u);source=np.asarray(source);labels=np.asarray(labels,dtype=float);j=np.asarray(j);t=np.asarray(t);tcost=np.asarray(tcost);jcost=np.asarray(jcost)
        # Three same-pass semantic states plus a separately scaled metadata
        # block. No answer or source content is a raw identity feature.
        blocks=np.split(h,3,axis=1);meta=np.concatenate([u,source],1);mean=meta[fit].mean(0);std=np.maximum(meta[fit].std(0),1e-6);blocks.append((meta-mean)/std);scales=[max(1e-8,float(np.sqrt(np.mean(np.square(b[fit]).sum(1))))) for b in blocks];x=np.concatenate([b/s for b,s in zip(blocks,scales)]+[np.ones((len(rows),1))],1);xf=x[fit];coef=xf.T@np.linalg.solve(xf@xf.T+np.eye(int(fit.sum())),labels[fit]);answer_prob=np.clip(x@coef,0,1)
        prior=DecisionTreeRegressor(max_depth=2,min_samples_leaf=20,random_state=287);prior.fit(source[fit],labels[fit]);input_prob=np.clip(prior.predict(source),0,1);profiles=[]
        for pre in [0,.25,.5,.75,1]:
            for post in [0,.25,.5,.75,1,float('inf')]:
                attempted=(input_prob>pre) if post<1 else np.zeros(len(rows),dtype=bool);exits=attempted&(answer_prob>post);policy=np.where(exits[:,None],t,j);cost=attempted*tcost+(~exits)*jcost;domains={};feasible=True
                for domain in ['native_fit','human_chart_train']:
                    m=valid&np.asarray([r['curriculum']==domain for r in rows]);counts=policy[m].sum(0);target=np.maximum(j[m].sum(0),t[m].sum(0));feasible=feasible and bool(np.all(counts>=target));domains[domain]=dict(n=int(m.sum()),policy_counts=counts.tolist(),joint_counts=j[m].sum(0).tolist(),text_counts=t[m].sum(0).tolist())
                profiles.append(dict(pre_threshold=pre,answer_threshold=post,feasible=feasible,forecast_gpu_seconds=float(cost[valid].sum()),attempted_text=int(attempted[valid].sum()),text_exits=int(exits[valid].sum()),domains=domains))
        feasible=[p for p in profiles if p['feasible']];chosen=min(feasible,key=lambda p:(p['forecast_gpu_seconds'],p['attempted_text'],-p['pre_threshold'],-p['answer_threshold'])) if feasible else None
        folder=HERE/family;folder.mkdir(parents=True,exist_ok=True);np.savez(folder/'weights.npz',coefficients=coef,scales=np.asarray(scales),metadata_mean=mean,metadata_std=std,prior_left=prior.tree_.children_left,prior_right=prior.tree_.children_right,prior_feature=prior.tree_.feature,prior_threshold=prior.tree_.threshold,prior_value=prior.tree_.value.reshape(-1));(folder/'INPUT_PRIOR.txt').write_text(export_text(prior,feature_names=list(observable_features(rows[0]))));atomic(folder/'PROFILES.json',profiles);write(folder/'SCORES.jsonl',[dict(id=r['id'],split=split[r['id']],curriculum=r['curriculum'],input_adequacy=float(input_prob[i]),answer_adequacy=float(answer_prob[i]),source_checked_target=int(labels[i])) for i,r in enumerate(rows)])
        result[family]=dict(train=int(fit.sum()),validation=int(valid.sum()),supported_training_positives=int(labels[fit].sum()),supported_validation_positives=int(labels[valid].sum()),adequacy_validation_auc=float(roc_auc_score(labels[valid],answer_prob[valid])) if len(set(labels[valid]))==2 else None,adequacy_training_auc=float(roc_auc_score(labels[fit],answer_prob[fit])) if len(set(labels[fit]))==2 else None,chosen=chosen,feasible_profiles=len(feasible),forecast_joint_gpu_seconds=float(jcost[valid].sum()),forecast_text_gpu_seconds=float(tcost[valid].sum()),nontrivial_forecast_promising=bool(chosen and 0<chosen['text_exits']<int(valid.sum()) and chosen['forecast_gpu_seconds']<float(jcost[valid].sum())),full_planning_baseline_not_yet_checked=True,head_bytes=(folder/'weights.npz').stat().st_size)
    atomic(HERE/'RESULTS.json',dict(models=result,all_models_forecast_promising=len(result)==len(FAMILIES) and all(v['nontrivial_forecast_promising'] for v in result.values()),actual_warm_cost_not_measured=True,not_a_full_benchmark_or_prospective_success=True,no_eval_records_fit_or_calibrate=True))
    print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--family',action='append',choices=FAMILIES);main(p.parse_args().family)
