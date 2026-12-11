"""FIT-source CV compares raw visual reading signals and cached reflection."""
import hashlib,json,time
import joblib,numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss,roc_auc_score
from systems.b179_visual_decoder_value.collect import HERE,ROOT,SOURCE
from systems.b178_solver_prefill_value.data import quality
from systems.b156_native_source_clean_policy.native import atomic

KINDS=['metadata','uncertainty','state','policy_uncertainty','policy_state','joint']


def vector(path,kind):
    with np.load(path) as v:
        parts=[v['metadata']]
        if kind in ['uncertainty','state','joint']:parts.insert(0,v['uncertainty'])
        if kind in ['state','joint']:parts.insert(0,v['hidden'])
        if kind in ['policy_uncertainty','policy_state','joint']:parts.insert(0,v['policy_uncertainty'])
        if kind in ['policy_state','joint']:parts.insert(0,v['policy_hidden'])
        out=np.concatenate(parts).astype(np.float64)
    assert np.isfinite(out).all()
    return out


def configurations():
    for kind in KINDS:
        for balanced in [False,True]:
            for c in [.001,.01,.1]:yield dict(feature_set=kind,estimator='linear',C=c,balanced=balanced)
            if kind in ['metadata','uncertainty','policy_uncertainty']:yield dict(feature_set=kind,estimator='tree',balanced=balanced)


def fit(x,y,cfg):
    if cfg['estimator']=='linear':
        scale=StandardScaler().fit(x);z=scale.transform(x)
        model=LogisticRegression(C=cfg['C'],solver='liblinear',dual=x.shape[1]>len(x),max_iter=3000,random_state=179)
    else:
        scale=None;z=x
        model=HistGradientBoostingClassifier(max_iter=100,max_depth=2,min_samples_leaf=20,l2_regularization=10.,
            learning_rate=.1,max_bins=63,early_stopping=False,random_state=179)
    count=np.bincount(y,minlength=2);weights=len(y)/(2*count[y]) if cfg['balanced'] else None
    model.fit(z,y,sample_weight=weights)
    return dict(model=model,scale=scale,configuration=cfg)


def predict(bundle,x):return bundle['model'].predict_proba(bundle['scale'].transform(x) if bundle['scale'] is not None else x)[:,1]


def main(families=None):
    results={};families=families or ['q3','q35','gemma4_e4b']
    for family in families:
        paths=sorted((HERE/'states/fit'/family).glob('*.json'));assert len(paths)==512
        records=[json.loads(p.read_text()) for p in paths];eligible=[(p,r) for p,r in zip(paths,records) if r['eligible']]
        y=[];groups=[]
        for p,r in eligible:
            before,after=quality(family,r['id'],'fit');y.append(int((after>before).any()));groups.append(r['source_group_id'])
        y=np.asarray(y);groups=np.asarray(groups)
        arrays={kind:np.asarray([vector(p.with_suffix('.npz'),kind) for p,r in eligible]) for kind in KINDS}
        trials=[];tick=time.perf_counter()
        for cfg in configurations():
            coverage=[];loss=[];x=arrays[cfg['feature_set']]
            for train,valid in GroupKFold(5).split(x,y,groups):
                model=fit(x[train],y[train],cfg);prob=predict(model,x[valid]);boundary=min(prob[y[valid]==1],default=np.inf)
                coverage.append(float((prob<boundary).mean()));loss.append(float(log_loss(y[valid],prob,labels=[0,1])))
            trials.append(dict(configuration=cfg,safe_fit_cv_coverage=float(np.mean(coverage)),fit_cv_log_loss=float(np.mean(loss))))
        preference={kind:-i for i,kind in enumerate(KINDS)}
        best=max(trials,key=lambda t:(t['safe_fit_cv_coverage'],-t['fit_cv_log_loss'],preference[t['configuration']['feature_set']]))
        kind=best['configuration']['feature_set'];bundle=fit(arrays[kind],y,best['configuration'])
        folder=HERE/'heads'/family;folder.mkdir(parents=True,exist_ok=True);joblib.dump(bundle,folder/'value.joblib')
        atomic(folder/'TRAINING_RESULT.json',dict(eligible=len(y),source_groups=len(set(groups)),selected=best,trials=trials,
            seconds=time.perf_counter()-tick,no_calibration_weight_updates=True,features_from_real_visual_reading=True))
        cpaths=sorted((HERE/'states/calibration'/family).glob('*.json'));assert len(cpaths)==128
        cal=[json.loads(p.read_text()) for p in cpaths];scores={};before={};after={};refcost={};saved={};extra=0.
        for p,r in zip(cpaths,cal):
            qid=r['id'];b,a=quality(family,qid,'calibration');before[qid]=b;after[qid]=a
            scores[qid]=float(predict(bundle,vector(p.with_suffix('.npz'),kind)[None])[0]) if r['eligible'] else 1e30
            ref=json.loads((ROOT/'experiments/b158_native_continuation_value/reference'/family/p.name).read_text())['reference']
            refcost[qid]=ref['gpu_seconds'];timeline={};available={0:0.,1:0.};stages=ref['trace']
            deps={'visual':[],'text':[],'solve':['visual','text']} if family!='q35' else {'prefix':[],'search':[],
                'locate':['search'],'ground':['locate'],'text':['search'],'solve':['prefix','search','locate','ground','text']}
            for stage in stages:
                name=stage['stage'];actor=stage['actor'];start=max([available[actor]]+[timeline[d][1] for d in deps[name]])
                end=start+stage['wall_seconds'];timeline[name]=(start,end);available[actor]=end
            root='prefix' if family=='q35' else 'visual'
            gate_time=timeline[root][1]+r['generation']['feature_seconds']+r['cached_policy_wall_seconds']*(kind.startswith('policy') or kind=='joint')
            # Conservative structural screen: credit no partially spent stage.
            saved[qid]=sum(s['generation_gpu_seconds'] for s in stages if timeline[s['stage']][0]>gate_time)
            extra+=r['generation']['feature_gpu_seconds']*(kind!='metadata')
            if kind.startswith('policy') or kind=='joint':extra+=r['cached_policy_gpu_seconds']
        ids=[r['id'] for r in cal if r['eligible']]
        lower=min([scores[q] for q in ids if (after[q]>before[q]).any()],default=1.)
        accepted=[q for q in ids if scores[q]<lower];upper=max([scores[q] for q in accepted],default=-1.);threshold=(upper+lower)/2
        delta=sum((before[q]-after[q] for q in accepted),np.zeros(3,dtype=int))
        forecast=100*(sum(saved[q] for q in accepted)-extra)/sum(refcost.values())
        for p,r in zip(cpaths,cal):atomic(HERE/'calibration'/family/p.name,dict(id=r['id'],eligible=r['eligible'],probability_continue=scores[r['id']],accepted=r['id'] in accepted))
        root='direct' if family=='q35' else 'visual'
        head=dict(family=family,feature_set=kind,value_path=str(folder/'value.joblib'),value_sha256=hashlib.sha256((folder/'value.joblib').read_bytes()).hexdigest(),
            threshold=threshold,profile='full' if family=='q35' else 'fusion',capture_raw_features=kind in ['uncertainty','state','joint'],
            cached_reflection=kind.startswith('policy') or kind=='joint',nodes={root:dict(enabled=True,margin=-threshold),'text':dict(enabled=False)},
            confirmation_used=False,calibration_weight_updates=False)
        atomic(HERE/'calibrated'/family/'selected.json',head)
        results[family]=dict(accepted=len(accepted),feature_set=kind,quality_delta_counts=delta.tolist(),risk_AUC=float(roc_auc_score(
            [int((after[q]>before[q]).any()) for q in ids],[scores[q] for q in ids])),
            estimated_unstarted_work_gpu_reduction_percent=forecast,estimated_DAG_times_not_actual_execution=True,
            extra_policy_forward=head['cached_reflection'],partial_inflight_cancellation_not_credited=True,
            classifier_and_capture_overhead_still_require_actual_matched_measurement=True)
        print(json.dumps(dict(family=family,screen=results[family])),flush=True)
    atomic(HERE/('DEVELOPMENT_SCREEN.json' if len(families)==3 else 'PARTIAL_SCREEN_'+'_'.join(families)+'.json'),dict(models=results,
        all_model_screen_promising=len(families)==3 and all(v['estimated_unstarted_work_gpu_reduction_percent']>=5 for v in results.values()),
        quality_cost_success_demonstrated=False,confirmation_used=False))


if __name__=='__main__':main()
