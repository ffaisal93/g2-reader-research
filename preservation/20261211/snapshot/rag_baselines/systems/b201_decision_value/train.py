"""Select cheap heads for routing utility, rather than global regression MSE.

FIT paper-grouped predictions select the learner; CAL selects only a switch
threshold and continuation profile. No confirmation answers are opened here.
OOF threshold/model selection is optimistic development selection, never an
unbiased held-out policy-performance claim.
"""
import json,time
import joblib,numpy as np
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from systems.b191_joint_first_value.collect import ROOT,HERE as BASE
from systems.b191_joint_first_value.train import loadx
from systems.b156_native_source_clean_policy.native import atomic
HERE=ROOT/'experiments/b201_decision_value';KEYS=['correct','factually_correct','complete']

def fit(x,y,learner,balanced):
    weights=None
    if balanced:
        sign=np.sign(y.sum(1));counts={s:max(1,int((sign==s).sum())) for s in [-1,0,1]};weights=np.asarray([len(y)/(3*counts[s]) for s in sign])
    scale=StandardScaler().fit(x);z=scale.transform(x)
    if learner=='ridge':model=Ridge(alpha=100.)
    elif learner=='trees':model=ExtraTreesRegressor(n_estimators=128,max_depth=6,min_samples_leaf=8,max_features=.7,n_jobs=4,random_state=201)
    else:model=MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=7,learning_rate=.05,l2_regularization=10.,early_stopping=False,random_state=201))
    model.fit(z,y,sample_weight=weights);return dict(scale=scale,model=model)

def predict(b,x):return b['model'].predict(b['scale'].transform(x))

def best_prefix(scores,y,max_routes):
    order=np.argsort(-scores,kind='stable');options=[(0,0)]
    cumulative=np.cumsum(y[order],axis=0)
    for n in range(1,max_routes+1):
        if n<len(scores) and scores[order[n-1]]==scores[order[n]]:continue
        if (cumulative[n-1]>=0).all():options.append((int(cumulative[n-1].sum()),n))
    gain,n=max(options,key=lambda v:(v[0],-v[1]));return gain,n

def labels(bank,split,family,records):
    mapping=json.loads((bank/'teacher/MAP.json').read_text());g=[]
    for r in records:
        v=[]
        for arm in ['joint','full']:
            uid=mapping[split+'::'+family+'::'+arm+'::'+r['id']];judge=json.loads((bank/'teacher/primary'/(uid+'.json')).read_text())['judge'];v.append([int(judge[k]) for k in KEYS])
        if not r['reference_answer'].strip():v[1]=v[0]
        g.append(v)
    return np.asarray(g)

def costs(family,backend,cp,cr):
    fc=[];fl=[];jc=[];jl=[];rc=[];rl=[];planning=[];solving=[];j0=[];l0=[]
    for p,r in zip(cp,cr):
        exp='b178_solver_prefill_value' if family=='q3' else 'b186_marginal_metric_value';v=json.loads((ROOT/'experiments'/exp/'calibration_serving'/family/p.name).read_text())['modes']['always_reference'];fc.append(v['gpu_seconds']);fl.append(v['response_seconds'])
        exp='b188_q3_single_call_calibration' if family=='q3' else 'b187_single_call_calibration';v=json.loads((ROOT/'experiments'/exp/'records'/family/p.name).read_text())['arms']['joint_aligned_visual_priority'];j0.append(v['generation_gpu_seconds']);l0.append(v['wall_seconds']);jc.append(v['generation_gpu_seconds']+r['generation']['feature_gpu_seconds']);jl.append(v['wall_seconds']+r['generation']['feature_seconds'])
        if backend=='reuse':
            trace=r['continuation_trace'];rc.append(sum(v['generation_gpu_seconds']+v.get('feature_gpu_seconds',0.) for v in trace));rl.append(sum(v['wall_seconds'] for v in trace));planning.append(sum(v['wall_seconds'] for v in trace[:3]));solving.append(trace[3]['wall_seconds'])
    fc,fl,jc,jl=map(np.asarray,[fc,fl,jc,jl])
    if backend=='reuse':
        rc,rl=map(np.asarray,[rc,rl]);bg=np.sum(j0)+rc.sum();bl=np.sum(np.maximum(l0,planning)+solving)
    else:rc=fc;rl=fl;bg=fc.sum();bl=fl.sum()
    return fc,fl,jc,jl,rc,rl,float(bg),float(bl)

def main():
    atomic(HERE/'PROTOCOL.json',dict(created_unix=time.time(),confirmation_loaded=False,fresh_confirmation_required=True,
        features=['uncertainty35','support87'],learners=['ridge100','extra_trees_depth6_leaf8','hist_gradient100_leaf7_l2_10'],weights=['uniform','inverse_frequency_of_negative_zero_positive_training_gain'],
        learner_selection='Max summed three-metric gain from FIT paper-grouped OOF threshold prefixes, every metric nonnegative, at most half routed; ties fewer routes then MSE.',
        calibration='Max summed metric gain with no metric loss vs cheap joint, within1pp of always-refine, >=5% GPU/latency saving vs both full controls; ties lower GPU.',
        note='OOF threshold and learner selection is development selection; not an unbiased policy estimate.',online_extra_model_forwards=0,online_teacher=False))
    result={}
    for family in ['q3','q35']:
        profiles={}
        for backend,experiment in [('legacy','b191_joint_first_value'),('reuse','b194_joint_reuse_value')]:
            bank=ROOT/'experiments'/experiment;paths=sorted((bank/'states/fit'/family).glob('*.json'));records=[json.loads(p.read_text()) for p in paths];g=labels(bank,'fit',family,records);y=g[:,1]-g[:,0];groups=[r['source_group_id'] for r in records];arrays={k:loadx(paths,k) for k in ['uncertainty','support']};trials=[]
            for kind,x in arrays.items():
                for learner in ['ridge','trees','hist']:
                    for balanced in [False,True]:
                        prediction=np.zeros_like(y,dtype=float)
                        for tr,va in GroupKFold(5).split(x,y,groups):prediction[va]=predict(fit(x[tr],y[tr],learner,balanced),x[va])
                        gain,n=best_prefix(prediction.mean(1),y,len(y)//2)
                        trials.append(dict(kind=kind,learner=learner,balanced=balanced,fit_oof_selected_gain_sum=gain,fit_oof_selected_routes=n,mse=float(np.mean((prediction-y)**2))))
            best=max(trials,key=lambda r:(r['fit_oof_selected_gain_sum'],-r['fit_oof_selected_routes'],-r['mse']));bundle=fit(arrays[best['kind']],y,best['learner'],best['balanced']);folder=HERE/family/backend;folder.mkdir(parents=True,exist_ok=True);joblib.dump(bundle,folder/'head.joblib')
            cp=sorted((bank/'states/calibration'/family).glob('*.json'));cr=[json.loads(p.read_text()) for p in cp];cg=labels(bank,'calibration',family,cr);scores=predict(bundle,loadx(cp,best['kind'])).mean(1);order=np.argsort(-scores,kind='stable')
            fc,fl,jc,jl,rc,rl,bg,bl=costs(family,backend,cp,cr);options=[]
            for n in range(129):
                if 0<n<128 and scores[order[n-1]]==scores[order[n]]:continue
                use=np.zeros(128,dtype=bool);use[order[:n]]=True;v=np.where(use[:,None],cg[:,1],cg[:,0]);delta=(v-cg[:,0]).sum(0);gpu=jc.sum()+rc[use].sum();lat=jl.sum()+rl[use].sum()
                floor=np.maximum(cg[:,0].sum(0),cg[:,1].sum(0))-.01*len(cr)
                if (delta>=0).all() and (v.sum(0)>=floor).all() and gpu<=.95*min(fc.sum(),bg) and lat<=.95*min(fl.sum(),bl):options.append(dict(n=n,gain=int(delta.sum()),gpu=float(gpu),lat=float(lat)))
            choice=max(options,key=lambda r:(r['gain'],-r['gpu'])) if options else None
            if choice is None:
                out=dict(feasible=False,selected_model=best,trials=trials)
            else:
                n=choice['n'];tau=float((scores[order[n-1]]+scores[order[n]])/2) if 0<n<128 else (1e30 if n==0 else -1e30);use=scores>tau;v=np.where(use[:,None],cg[:,1],cg[:,0])
                out=dict(feasible=True,selected_model=best,trials=trials,threshold=tau,continue_cases=int(use.sum()),joint_quality_percent=(100*cg[:,0].mean(0)).tolist(),adaptive_quality_percent=(100*v.mean(0)).tolist(),delta_vs_joint_counts=(v-cg[:,0]).sum(0).tolist(),calibration_gain_sum=int((v-cg[:,0]).sum()),forecast_gpu_seconds=choice['gpu'],forecast_latency_seconds=choice['lat'],forecast_gpu_saving_vs_legacy_percent=100*(1-choice['gpu']/fc.sum()),forecast_latency_saving_vs_legacy_percent=100*(1-choice['lat']/fl.sum()),forecast_gpu_saving_vs_profile_percent=100*(1-choice['gpu']/bg),forecast_latency_saving_vs_profile_percent=100*(1-choice['lat']/bl),actual_serving_not_done=True)
                np.savez_compressed(folder/'CAL.npz',ids=np.asarray([r['id'] for r in cr]),scores=scores,use=use,grades=cg)
            atomic(folder/'RESULTS.json',out);profiles[backend]=out;print(json.dumps(dict(family=family,backend=backend,**out)),flush=True)
        eligible=[(k,v) for k,v in profiles.items() if v['feasible']]
        selected=max(eligible,key=lambda kv:(kv[1]['calibration_gain_sum'],-kv[1]['forecast_gpu_seconds']))[0] if eligible else None
        result[family]=dict(selected_profile=selected,profiles=profiles)
    atomic(HERE/'RESULTS.json',dict(families=result,confirmation_used=False,forecast_only=True,verified_success=False))

if __name__=='__main__':main()
