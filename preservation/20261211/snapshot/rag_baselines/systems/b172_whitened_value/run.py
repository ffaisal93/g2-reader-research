"""FIT-source-CV whitening ablation inspired by LatentGate; native value labels.

Uses only already captured states and grades. Research inspiration is about
representation geometry, not evidence that this works for QA stopping.
"""
import hashlib,itertools,json,time
from pathlib import Path
import joblib,numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss,roc_auc_score
from systems.b172_whitened_value.model import WhitenedValue
from systems.b164_cheap_first_native.collect import HERE as CHEAP,SOURCE,ROOT
from systems.b156_native_source_clean_policy.native import atomic
HERE=ROOT/'experiments/b172_whitened_value'
KEYS=['correct','factually_correct','complete']

def vector(path):
    with np.load(path) as v:return np.concatenate([v['hidden'],v['uncertainty'],v['metadata']]).astype(np.float64),len(v['hidden'])

def pca_fit(x,hidden):return PCA(n_components=min(64,len(x)-1),svd_solver='randomized',iterated_power=4,random_state=172).fit(x[:,:hidden])

def projected(pca,x,hidden,d):
    z=(x[:,:hidden]-pca.mean_)@pca.components_[:d].T
    z/=np.sqrt(np.maximum(pca.explained_variance_[:d],1e-8))
    return np.concatenate([z,x[:,hidden:]],axis=1)

def fit_head(pca,x,y,hidden,cfg):
    z=projected(pca,x,hidden,cfg['dimensions']);scale=StandardScaler().fit(z)
    classifier=LogisticRegression(C=cfg['C'],class_weight='balanced' if cfg['balanced'] else None,solver='liblinear',max_iter=2000,random_state=172).fit(scale.transform(z),y)
    return WhitenedValue(pca,cfg['dimensions'],hidden,scale,classifier)

def main():
    cheapmap=json.loads((CHEAP/'teacher/MAP.json').read_text());fullroots={'fit':ROOT/'experiments/b159_native_refinement_value','calibration':ROOT/'experiments/b158_native_continuation_value'}
    fullmaps={s:json.loads((p/'teacher/MAP.json').read_text()) for s,p in fullroots.items()};models={}
    def quality(family,r,split):
        b=json.loads((CHEAP/'teacher/primary'/(cheapmap[split+'::'+family+'::'+r['id']]+'.json')).read_text())['judge']
        a=json.loads((fullroots[split]/'teacher/primary'/(fullmaps[split][family+'::'+r['id']]+'.json')).read_text())['judge']
        return np.array([int(b[k]) for k in KEYS]),np.array([int(a[k]) for k in KEYS])
    for family in ['q3','q35','gemma4_e4b']:
        paths=[p for p in sorted((CHEAP/'candidates/fit'/family).glob('*.json')) if json.loads(p.read_text())['eligible']]
        records=[json.loads(p.read_text()) for p in paths];ys=[]
        for r in records:b,a=quality(family,r,'fit');ys.append(int((a>b).any()))
        x=np.array([vector(p.with_suffix('.npz'))[0] for p in paths]);hidden=vector(paths[0].with_suffix('.npz'))[1];y=np.array(ys);groups=np.array([r['source_group_id'] for r in records])
        cfgs=[dict(dimensions=d,C=c,balanced=b) for d,c,b in itertools.product([8,16,32,64],[.001,.01,.1,1.],[False,True])]
        trials=[dict(configuration=c,coverage=[],loss=[]) for c in cfgs];tick=time.perf_counter()
        for train,valid in GroupKFold(5).split(x,y,groups):
            pca=pca_fit(x[train],hidden)
            for trial in trials:
                model=fit_head(pca,x[train],y[train],hidden,trial['configuration']);p=model.predict_proba(x[valid])[:,1]
                boundary=p[y[valid]==1].min() if (y[valid]==1).any() else np.inf
                trial['coverage'].append(float((p<boundary).mean()));trial['loss'].append(float(log_loss(y[valid],p,labels=[0,1])))
        for t in trials:t.update(safe_fit_cv_coverage=float(np.mean(t.pop('coverage'))),fit_cv_log_loss=float(np.mean(t.pop('loss'))))
        best=max(trials,key=lambda t:(t['safe_fit_cv_coverage'],-t['fit_cv_log_loss'],-t['configuration']['dimensions']))
        model=fit_head(pca_fit(x,hidden),x,y,hidden,best['configuration']);folder=HERE/'heads'/family;folder.mkdir(parents=True,exist_ok=True)
        joblib.dump(dict(model=model,scale=None,configuration=best['configuration']),folder/'value.joblib')
        atomic(folder/'TRAINING_RESULT.json',dict(fit_states=len(y),source_groups=len(set(groups)),selected=best,trials=trials,
            seconds=time.perf_counter()-tick,pca_fitted_inside_each_FIT_source_fold=True,calibration_weight_updates=False))
        calpaths=sorted((CHEAP/'candidates/calibration'/family).glob('*.json'));assert len(calpaths)==128
        scores={};before={};after={};eligible=[];cheap_gpu=0.;reference_gpu=0.;ref_by_id={}
        for path in calpaths:
            r=json.loads(path.read_text());qid=r['id'];b,a=quality(family,r,'calibration');before[qid]=b;after[qid]=a
            scores[qid]=-float(model.predict_proba(vector(path.with_suffix('.npz'))[0][None])[0,1]) if r['eligible'] else -1e30
            if r['eligible']:eligible.append(qid)
            ref=json.loads((fullroots['calibration']/'reference'/family/path.name).read_text())['reference'];ref_by_id[qid]=ref['gpu_seconds'];reference_gpu+=ref['gpu_seconds']
            cheap_gpu+=r['generation']['generation_gpu_seconds']+r['generation'].get('feature_gpu_seconds',0.)
        bad=[scores[q] for q in eligible if (after[q]>before[q]).any()];lower=max(bad,default=-np.inf)
        accepted=[q for q in eligible if scores[q]>lower];upper=min([scores[q] for q in accepted],default=1e30)
        margin=float((lower+upper)/2) if accepted and np.isfinite(lower) else float(upper)
        delta=sum((before[q]-after[q] for q in accepted),np.zeros(3,dtype=int));assert (delta>=0).all()
        for path in calpaths:
            r=json.loads(path.read_text());atomic(HERE/'calibration'/family/path.name,dict(id=r['id'],eligible=r['eligible'],score=scores[r['id']],accepted=r['id'] in accepted))
        labels=[int((after[q]>before[q]).any()) for q in eligible];auc=float(roc_auc_score(labels,[-scores[q] for q in eligible]))
        net=100*(sum(ref_by_id[q] for q in accepted)-cheap_gpu)/reference_gpu
        head=json.loads((CHEAP/'calibrated'/family/'selected.json').read_text());head.update(feature_set='state',capture_same_pass_features=True,
            value_path=str((folder/'value.joblib').resolve()),value_sha256=hashlib.sha256((folder/'value.joblib').read_bytes()).hexdigest(),margin=margin,
            feature_transform='FIT-only PCA whitening of hidden states, appended existing uncertainty/metadata, linear value classifier')
        atomic(HERE/'calibrated'/family/'selected.json',head)
        models[family]=dict(selected=best,accepted=len(accepted),calibration_risk_AUC=auc,quality_delta_counts=delta.tolist(),net_gpu_forecast_percent=net,
            same_underlying_candidates_and_full_counterfactuals_as_B164=True,actual_cascade_execution_required=True)
        print(json.dumps(dict(family=family,screen=models[family])),flush=True)
    atomic(HERE/'RESULTS.json',dict(models=models,success_demonstrated=False,new_generations=0,new_teacher_calls=0,confirmation_used=False,
        all_model_screen_promising=all(r['accepted']>0 and r['net_gpu_forecast_percent']>=5 for r in models.values()),
        inspiration='https://aclanthology.org/2026.acl-industry.153/',claim='Geometry ablation only; no transfer of published agent-classification results to QA stopping is assumed.'))

if __name__=='__main__':main()
