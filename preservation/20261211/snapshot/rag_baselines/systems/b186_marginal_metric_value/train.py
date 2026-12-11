"""Predict signed refinement gains, rather than treating every gain as equally risky."""
import hashlib,json
import joblib,numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from systems.b179_visual_decoder_value.train import vector
from systems.b178_solver_prefill_value.data import quality,ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import atomic
OLD=ROOT/'experiments/b179_visual_decoder_value';HERE=ROOT/'experiments/b186_marginal_metric_value'

def main():
    results={}
    for family in ['q3','q35','gemma4_e4b']:
        paths=sorted((OLD/'states/fit'/family).glob('*.json'));records=[json.loads(p.read_text()) for p in paths];assert len(paths)==512
        labels=np.asarray([quality(family,r['id'],'fit')[1]-quality(family,r['id'],'fit')[0] for r in records]);groups=[r['source_group_id'] for r in records]
        features={k:np.asarray([vector(p.with_suffix('.npz'),k) for p in paths]) for k in ['uncertainty','state']};trials=[]
        for kind in features:
            x=features[kind]
            for alpha in [1.,10.,100.]:
                predictions=np.empty_like(labels,dtype=float)
                for train,valid in GroupKFold(5).split(x,labels,groups):
                    steps=[StandardScaler()]+([PCA(n_components=32,svd_solver='randomized',random_state=186)] if kind=='state' else [])+[Ridge(alpha=alpha)]
                    model=make_pipeline(*steps).fit(x[train],labels[train]);predictions[valid]=model.predict(x[valid])
                trials.append(dict(kind=kind,alpha=alpha,source_cv_mse=float(np.mean((predictions-labels)**2))))
        best=min(trials,key=lambda t:(t['source_cv_mse'],t['kind']=='state'));kind=best['kind'];steps=[StandardScaler()]+([PCA(n_components=32,svd_solver='randomized',random_state=186)] if kind=='state' else [])+[Ridge(alpha=best['alpha'])]
        model=make_pipeline(*steps).fit(features[kind],labels);folder=HERE/'heads'/family;folder.mkdir(parents=True,exist_ok=True);joblib.dump(model,folder/'value.joblib')
        cpaths=sorted((OLD/'states/calibration'/family).glob('*.json'));assert len(cpaths)==128
        cr=[json.loads(p.read_text()) for p in cpaths];x=np.asarray([vector(p.with_suffix('.npz'),kind) for p in cpaths]);pred=model.predict(x);score=pred.max(1)
        deltas=np.asarray([quality(family,r['id'],'calibration')[0]-quality(family,r['id'],'calibration')[1] for r in cr]);order=np.argsort(score,kind='stable');best_n=0
        # One threshold; all three aggregate metrics constrained independently.
        # This is development calibration, not a noninferiority guarantee.
        for n in range(1,129):
            ids=order[:n]
            if all(cr[i]['eligible'] for i in ids) and (deltas[ids].sum(0)>=0).all():best_n=n
        accepted=order[:best_n];boundary=float((score[order[best_n-1]]+score[order[best_n]])/2) if 0<best_n<128 else (-1e30 if best_n==0 else 1e30)
        # Cost screen credits final SOLVE only: it is certainly unstarted when
        # the visual draft finishes. Parallel inflight work gets no credit.
        ref=[];saved=[]
        for p in cpaths:
            r=json.loads((ROOT/'experiments/b158_native_continuation_value/reference'/family/p.name).read_text())['reference'];ref.append(r['gpu_seconds']);saved.append(sum(v['generation_gpu_seconds'] for v in r['trace'] if v['stage']=='solve'))
        extra=sum(r['generation']['feature_gpu_seconds'] for r in cr)
        forecast=100*(sum(saved[i] for i in accepted)-extra)/sum(ref)
        result=dict(configuration=best,trials=trials,accepted=best_n,delta_counts=deltas[accepted].sum(0).tolist() if best_n else [0,0,0],threshold=boundary,conservative_solver_only_gpu_forecast=forecast,actual_serving_not_done=True,calibration_only=True,confirmation_used=False)
        atomic(folder/'SCREEN.json',result);results[family]=result;print(json.dumps(dict(family=family,accepted=best_n,forecast=forecast)),flush=True)
    atomic(HERE/'DEVELOPMENT_SCREEN.json',dict(models=results,verified_cost_quality_success=False,confirmation_used=False))
if __name__=='__main__':main()
