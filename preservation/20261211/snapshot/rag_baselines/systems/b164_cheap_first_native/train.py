"""FIT-only value learning; development screens the sequential cheap-first gate."""
import hashlib,json,time
from pathlib import Path
import joblib,numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
from systems.b164_cheap_first_native.collect import HERE,SOURCE,ROOT
from systems.b156_native_source_clean_policy.native import atomic
KEYS=['correct','factually_correct','complete']

def vector(path,kind):
    with np.load(path) as v:
        parts=[v['metadata']] if kind=='metadata' else [v['uncertainty'],v['metadata']]
        if kind=='state':parts.insert(0,v['hidden'])
        return np.concatenate(parts).astype(np.float64)

def configurations():
    for kind in ['metadata','uncertainty','state']:
        for balanced in [False,True]:
            for c in [.001,.01,.1]:yield dict(feature_set=kind,estimator='linear',balanced=balanced,C=c)
            if kind!='state':yield dict(feature_set=kind,estimator='tree',balanced=balanced)

def fit(x,y,cfg):
    if cfg['estimator']=='linear':
        scale=StandardScaler().fit(x);z=scale.transform(x)
        model=LogisticRegression(C=cfg['C'],solver='liblinear',dual=cfg['feature_set']=='state',max_iter=3000,random_state=164)
    else:
        scale=None;z=x
        model=HistGradientBoostingClassifier(max_iter=100,max_depth=2,min_samples_leaf=20,l2_regularization=10.,learning_rate=.1,
            max_bins=63,early_stopping=False,random_state=164)
    count=np.bincount(y,minlength=2);weights=len(y)/(2*count[y]) if cfg['balanced'] else None
    model.fit(z,y,sample_weight=weights);return dict(model=model,scale=scale,configuration=cfg)

def predict(bundle,x):return bundle['model'].predict_proba(bundle['scale'].transform(x) if bundle['scale'] is not None else x)[:,1]

def select(arrays,y,groups):
    folds=list(GroupKFold(5).split(arrays['metadata'],y,groups));trials=[]
    for cfg in configurations():
        x=arrays[cfg['feature_set']];coverage=[];loss=[]
        for train,valid in folds:
            bundle=fit(x[train],y[train],cfg);p=predict(bundle,x[valid]);boundary=float(p[y[valid]==1].min()) if (y[valid]==1).any() else float('inf')
            accepted=p<boundary;assert not (accepted & (y[valid]==1)).any()
            coverage.append(float(accepted.mean()));loss.append(float(log_loss(y[valid],p,labels=[0,1])))
        trials.append(dict(configuration=cfg,safe_fit_cv_coverage=float(np.mean(coverage)),fit_cv_log_loss=float(np.mean(loss))))
    preference={'metadata':2,'uncertainty':1,'state':0}
    best=max(trials,key=lambda v:(v['safe_fit_cv_coverage'],-v['fit_cv_log_loss'],preference[v['configuration']['feature_set']],v['configuration']['estimator']=='linear'))
    return fit(arrays[best['configuration']['feature_set']],y,best['configuration']),trials,best

def main():
    cheapmap=json.loads((HERE/'teacher/MAP.json').read_text())
    fullroots={'fit':ROOT/'experiments/b159_native_refinement_value','calibration':ROOT/'experiments/b158_native_continuation_value'}
    fullmaps={split:json.loads((folder/'teacher/MAP.json').read_text()) for split,folder in fullroots.items()};result={}
    def scores(family,qid,split):
        uid=cheapmap[split+'::'+family+'::'+qid];before=json.loads((HERE/'teacher/primary'/(uid+'.json')).read_text())['judge']
        uid=fullmaps[split][family+'::'+qid];after=json.loads((fullroots[split]/'teacher/primary'/(uid+'.json')).read_text())['judge']
        return np.asarray([int(before[k]) for k in KEYS]),np.asarray([int(after[k]) for k in KEYS])
    for family in ['q3','q35','gemma4_e4b']:
        paths=[];ys=[];groups=[]
        for path in sorted((HERE/'candidates/fit'/family).glob('*.json')):
            r=json.loads(path.read_text())
            if not r['eligible']:continue
            before,after=scores(family,r['id'],'fit');paths.append(path);ys.append(int((after>before).any()));groups.append(r['source_group_id'])
        arrays={kind:np.asarray([vector(p.with_suffix('.npz'),kind) for p in paths]) for kind in ['metadata','uncertainty','state']}
        tick=time.perf_counter();bundle,trials,best=select(arrays,np.asarray(ys),np.asarray(groups));dest=HERE/'heads'/family;dest.mkdir(parents=True,exist_ok=True);joblib.dump(bundle,dest/'value.joblib')
        atomic(dest/'TRAINING_RESULT.json',dict(fit_states=len(ys),source_groups=len(set(groups)),class_counts={str(v):ys.count(v) for v in [0,1]},
            selected=best,trials=trials,seconds=time.perf_counter()-tick,no_calibration_or_confirmation_weight_updates=True,
            vocabulary_or_raw_document_ids_not_classifier_features=True,reader_weights_frozen=True))
        cal=[json.loads(p.read_text()) for p in sorted((HERE/'candidates/calibration'/family).glob('*.json'))];assert len(cal)==128
        values={};before={};after={};eligible=[]
        for r in cal:
            b,a=scores(family,r['id'],'calibration');before[r['id']]=b;after[r['id']]=a
            score=-1e30
            if r['eligible']:
                x=vector(HERE/'candidates/calibration'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.npz'),best['configuration']['feature_set'])
                score=-float(predict(bundle,x[None])[0]);eligible.append(r['id'])
            values[r['id']]=score
        bad=[values[qid] for qid in eligible if (after[qid]>before[qid]).any()];lower=max(bad,default=-float('inf'))
        accepted=[qid for qid in eligible if values[qid]>lower];upper=min([values[qid] for qid in accepted],default=1e30)
        threshold=(lower+upper)/2 if accepted and np.isfinite(lower) else upper
        delta=np.sum([before[qid]-after[qid] if qid in accepted else np.zeros(3,dtype=int) for qid in values],axis=0)
        assert (delta>=0).all()
        total_ref=0.;estimated=0.;cheap_cost=0.;capture=best['configuration']['feature_set']!='metadata'
        for r in cal:
            qid=r['id'];reference=json.loads((fullroots['calibration']/'reference'/family/(hashlib.sha256(qid.encode()).hexdigest()+'.json')).read_text())['reference']
            c=r['generation']['generation_gpu_seconds']+r['generation'].get('feature_gpu_seconds',0.);cheap_cost+=c;total_ref+=reference['gpu_seconds'];estimated+=c+(reference['gpu_seconds'] if qid not in accepted else 0.)
            atomic(HERE/'calibration'/family/(hashlib.sha256(qid.encode()).hexdigest()+'.json'),dict(id=qid,eligible=r['eligible'],score=values[qid],accepted=qid in accepted))
        value=dict(family=family,feature_set=best['configuration']['feature_set'],capture_same_pass_features=capture,
            value_path=str((dest/'value.joblib').resolve()),value_sha256=hashlib.sha256((dest/'value.joblib').read_bytes()).hexdigest(),margin=threshold,
            profile='full' if family=='q35' else 'fusion',calibration_used_for_weight_updates=False,
            sequential_policy='Cheap text-only answer and CPU gate first; on rejection run the unchanged full program. No visual read is started before the decision.',
            confirmation_used=False)
        atomic(HERE/'calibrated'/family/'selected.json',value)
        result[family]=dict(accepted=len(accepted),accepted_ids=accepted,quality_delta_counts=delta.tolist(),
            estimated_gpu_reduction_percent=100*(1-estimated/total_ref),cheap_stage_total_gpu_seconds=cheap_cost,
            cost_components_from_separate_runs_not_actual_cascade_measurement=True,feature_set=best['configuration']['feature_set'],
            note='Conservatively charges captured-feature generation cost even if the chosen head will not require capture. Full reference timings may contain cold-shape costs; not a performance claim.')
        print(json.dumps(dict(family=family,development_screen=result[family])),flush=True)
    atomic(HERE/'DEVELOPMENT_SCREEN.json',dict(models=result,requires_actual_matched_serving=True,success_demonstrated=False,fresh_confirmation_used=False))

if __name__=='__main__':main()
