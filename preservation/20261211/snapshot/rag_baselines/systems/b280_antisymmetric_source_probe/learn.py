"""Tiny linear utility readout; CV only within source-grouped TRAIN contexts."""
import hashlib,json
import numpy as np
from sklearn.model_selection import GroupKFold
from systems.b280_antisymmetric_source_probe.collect import HERE,DATA
from systems.b279_order_balanced_source_selector.data import docs
from systems.b276_unanchored_cached_choice.run import FAMILIES
from systems.b156_native_source_clean_policy.native import read,atomic

def groups(rows):
    parents=list(range(len(rows)));seen={}
    def find(i):
        while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
        return i
    for i,r in enumerate(rows):
        for d in docs(r):
            if d in seen:parents[find(i)]=find(seen[d])
            else:seen[d]=i
    return np.asarray([find(i) for i in range(len(rows))])

def main():
    result={}
    for family in FAMILIES:
        rows=read(DATA/'data'/(family+'.jsonl'));blocks={k:[] for k in ['middle','late','final']}
        for r in rows:
            path=HERE/'features'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.npz');meta=json.loads(path.with_suffix('.json').read_text());assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['feature_sha256']
            with np.load(path) as arrays:
                for k in blocks:blocks[k].append(arrays[k][0].astype('float64')-arrays[k][1].astype('float64'))
        blocks={k:np.asarray(v) for k,v in blocks.items()};fit=np.asarray([r['split']=='fit' for r in rows]);check=np.asarray([r['split']=='check' for r in rows]);role=np.asarray([r['native'] for r in rows],dtype='float64')[:,None];y=np.asarray([np.asarray(r['quality']['text'])-r['quality']['joint'] for r in rows],dtype='float64')
        def features(train,test):
            scales=[max(1e-8,float(np.sqrt(np.mean(np.square(v[train]).sum(1))))) for v in blocks.values()]
            xtrain=np.concatenate([v[train]/s for v,s in zip(blocks.values(),scales)]+[role[train]],1);xtest=np.concatenate([v[test]/s for v,s in zip(blocks.values(),scales)]+[role[test]],1)
            return xtrain,xtest,scales
        def coefficients(x,target,alpha):return x.T@np.linalg.solve(x@x.T+np.eye(len(x))*alpha,target)
        indices=np.flatnonzero(fit);labels=groups([rows[i] for i in indices]);splits=list(GroupKFold(n_splits=5).split(indices,groups=labels));cv=[]
        for alpha in [.01,.1,1.,10.,100.,1000.]:
            prediction=np.empty_like(y[fit])
            for train,test in splits:
                a,b=indices[train],indices[test];xt,xv,_=features(a,b);prediction[test]=xv@coefficients(xt,y[a],alpha)
            cv.append(dict(alpha=alpha,mse=float(np.square(prediction-y[fit]).mean())))
        best=min(cv,key=lambda r:(r['mse'],-r['alpha']));xt,xall,scales=features(indices,np.arange(len(rows)));coef=coefficients(xt,y[fit],best['alpha']);prediction=xall@coef;take=prediction.mean(1)>0
        folder=HERE/'heads'/family;folder.mkdir(parents=True,exist_ok=True);np.savez(folder/'weights.npz',coefficients=coef,scales=np.asarray(scales));nativefit=fit&(role[:,0]>0);prior=y[nativefit].mean(0);j=np.asarray([r['quality']['joint'] for r in rows]);t=np.asarray([r['quality']['text'] for r in rows]);policy=np.where(take[:,None],t,j);constant=t if prior.mean()>0 else j;mask=check;values=dict(joint=j,text=t,training_prior=constant,source_probe=policy)
        result[family]=dict(check_cases=int(mask.sum()),percent={a:(100*v[mask].mean(0)).tolist() for a,v in values.items()},avg3={a:float(100*v[mask].mean()) for a,v in values.items()},text_routes=int(take[mask].sum()),repairs_vs_joint=((policy[mask]-j[mask])>0).sum(0).tolist(),harms_vs_joint=((policy[mask]-j[mask])<0).sum(0).tolist(),fit_cv=cv,chosen_alpha=best['alpha'],training_prior_delta=prior.tolist(),mean_query_gpu_seconds=float(np.mean([sum(z['query_gpu_seconds'] for z in json.loads((HERE/'features'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text())['scores'].values()) for r in rows if r['split']=='check'])),weight_bytes=(folder/'weights.npz').stat().st_size,trained_foundation_parameters=0)
        atomic(folder/'CONFIG.json',dict(alpha=best['alpha'],feature='Concatenated per-layer forward-minus-reverse last-query hidden vectors, each scaled by TRAIN RMS norm; native role column1 or auxiliary unassigned-role column0. No other intercept.',source_connected_group_cv=True,cv_folds=5,threshold=0,targets='Three actual quality differences, equally weighted MSE.',no_check_model_selection=True,auxiliary_does_not_establish_an_actor_prior=True,scales=scales,weight_sha256=hashlib.sha256((folder/'weights.npz').read_bytes()).hexdigest()))
        decisions=[dict(id=r['id'],split=r['split'],native=r['native'],predicted_delta=prediction[i].tolist(),choose_text=bool(take[i])) for i,r in enumerate(rows)];atomic(folder/'DECISIONS.json',decisions)
    atomic(HERE/'RESULTS.json',dict(models=result,development_not_fresh_confirmation=True,source_disjoint_weight_fit_and_native_check_including_distractors=True,no_actual_serving_or_full_benchmark_claim=True,method_not_a_new_generic_judge_probe=True))

if __name__=='__main__':main()
