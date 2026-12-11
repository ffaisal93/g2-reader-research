"""Same signed-value learning and constrained threshold rule for both models."""
import hashlib,json,time
import joblib,numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from systems.b191_joint_first_value.collect import HERE,ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import atomic
KEYS=['correct','factually_correct','complete'];KINDS=['uncertainty','support','state']

def loadx(paths,kind):
    values=[]
    for p in paths:
        with np.load(p.with_suffix('.npz')) as x:
            meta=x['metadata'][:10] if kind=='uncertainty' else x['metadata'];tail=np.concatenate([x['uncertainty'],meta]);v=np.concatenate([x['hidden'],tail]) if kind=='state' else tail
            values.append(v)
    return np.asarray(values,dtype=float)

def fit(x,y,kind,alpha):
    hidden=x.shape[1]-(25+62) if kind=='state' else 0
    # Metadata comprises10 generation/retrieval sizes+48 support+4 dispersion.
    hs=StandardScaler().fit(x[:,:hidden]) if hidden else None
    pca=PCA(n_components=32,svd_solver='randomized',random_state=191).fit(hs.transform(x[:,:hidden])) if hidden else None
    tail=StandardScaler().fit(x[:,hidden:]);z=tail.transform(x[:,hidden:])
    if hidden:z=np.concatenate([pca.transform(hs.transform(x[:,:hidden])),z],axis=1)
    model=Ridge(alpha=alpha).fit(z,y);return dict(hidden=hidden,hidden_scale=hs,pca=pca,tail_scale=tail,model=model,kind=kind,alpha=alpha)

def predict(b,x):
    h=b['hidden'];z=b['tail_scale'].transform(x[:,h:])
    if h:z=np.concatenate([b['pca'].transform(b['hidden_scale'].transform(x[:,:h])),z],axis=1)
    return b['model'].predict(z)

def main():
    mapping=json.loads((HERE/'teacher/MAP.json').read_text());gradecache={};results={}
    def grades(split,f,rows,arm):
        ans=[]
        for r in rows:
            uid=mapping[split+'::'+f+'::'+arm+'::'+r['id']]
            if uid not in gradecache:gradecache[uid]=json.loads((HERE/'teacher/primary'/(uid+'.json')).read_text())['judge']
            ans.append([int(gradecache[uid][k]) for k in KEYS])
        return np.asarray(ans)
    for family in ['q3','q35']:
        paths=sorted((HERE/'states/fit'/family).glob('*.json'));records=[json.loads(p.read_text()) for p in paths];assert len(paths)==512
        joint=grades('fit',family,records,'joint');full=grades('fit',family,records,'full');full[[not r['reference_answer'].strip() for r in records]]=joint[[not r['reference_answer'].strip() for r in records]];y=full-joint;groups=[r['source_group_id'] for r in records];arrays={k:loadx(paths,k) for k in KINDS};trials=[]
        for kind in KINDS:
            for alpha in [1.,10.,100.]:
                pred=np.zeros_like(y,dtype=float)
                for train,valid in GroupKFold(5).split(arrays[kind],y,groups):pred[valid]=predict(fit(arrays[kind][train],y[train],kind,alpha),arrays[kind][valid])
                trials.append(dict(kind=kind,alpha=alpha,fit_group_cv_mse=float(np.mean((pred-y)**2))))
        best=min(trials,key=lambda c:(c['fit_group_cv_mse'],KINDS.index(c['kind'])));bundle=fit(arrays[best['kind']],y,best['kind'],best['alpha']);folder=HERE/'heads'/family;folder.mkdir(parents=True,exist_ok=True);joblib.dump(bundle,folder/'value.joblib')
        cp=sorted((HERE/'states/calibration'/family).glob('*.json'));cr=[json.loads(p.read_text()) for p in cp];assert len(cp)==128
        j=grades('calibration',family,cr,'joint');f=grades('calibration',family,cr,'full');f[[not r['reference_answer'].strip() for r in cr]]=j[[not r['reference_answer'].strip() for r in cr]];prediction=predict(bundle,loadx(cp,best['kind']));scores=prediction.mean(1);order=np.argsort(-scores,kind='stable')
        fc=[];jc=[];fl=[];jl=[]
        for p,r in zip(cp,cr):
            exp='b178_solver_prefill_value' if family=='q3' else 'b186_marginal_metric_value';base=json.loads((ROOT/'experiments'/exp/'calibration_serving'/family/p.name).read_text());fc.append(base['modes']['always_reference']['gpu_seconds']);fl.append(base['modes']['always_reference']['response_seconds'])
            exp='b188_q3_single_call_calibration' if family=='q3' else 'b187_single_call_calibration';v=json.loads((ROOT/'experiments'/exp/'records'/family/p.name).read_text())['arms']['joint_aligned_visual_priority'];jc.append(v['generation_gpu_seconds']+r['generation']['feature_gpu_seconds']);jl.append(v['wall_seconds']+r['generation']['feature_seconds'])
        fc=np.asarray(fc);jc=np.asarray(jc);fl=np.asarray(fl);jl=np.asarray(jl);eligible=np.asarray([r['eligible'] for r in cr]);options=[]
        for n in range(129):
            if 0<n<128 and scores[order[n-1]]==scores[order[n]]:continue
            use=~eligible.copy();use[order[:n]]=True
            value=np.where(use[:,None],f,j);delta=value-j;cost=float(jc.sum()+fc[use].sum());gain=int(delta.sum())
            if (delta.sum(0)>=0).all() and cost<=.95*fc.sum() and jl.sum()+fl[use].sum()<=.95*fl.sum():options.append(dict(n=n,continue_cases=int(use.sum()),gain_sum_three=gain,forecast_gpu_seconds=cost,delta_counts=delta.sum(0).tolist()))
        bestgate=max(options,key=lambda x:(x['gain_sum_three'],-x['forecast_gpu_seconds'])) if options else dict(n=0,continue_cases=0,gain_sum_three=0,forecast_gpu_seconds=float(jc.sum()+fc[~eligible].sum()),delta_counts=(f[~eligible]-j[~eligible]).sum(0).tolist())
        n=bestgate['n'];threshold=float((scores[order[n-1]]+scores[order[n]])/2) if 0<n<128 else (1e30 if n==0 else -1e30)
        use=(scores>threshold)|(~eligible);value=np.where(use[:,None],f,j);assert value.shape==(128,3)
        cfg=dict(family=family,kind=best['kind'],threshold=threshold,value_path=str(folder/'value.joblib'),value_sha256=hashlib.sha256((folder/'value.joblib').read_bytes()).hexdigest(),full_profile='fusion' if family=='q3' else 'full',empty_joint_always_continues=True,empty_full_never_replaces_joint=True,all_max_new_tokens_at_most512=True,online_teacher=False)
        atomic(HERE/'calibrated'/family/'selected.json',cfg)
        out=dict(configuration=best,trials=trials,calibration_continue_cases=int(use.sum()),threshold=threshold,joint_quality_percent=(100*j.mean(0)).tolist(),full_quality_percent=(100*f.mean(0)).tolist(),adaptive_quality_percent=(100*value.mean(0)).tolist(),delta_vs_joint_counts=(value-j).sum(0).tolist(),forecast_gpu_saving_vs_full_percent=100*(1-bestgate['forecast_gpu_seconds']/fc.sum()),forecast_latency_saving_vs_full_percent=float(100*(1-(jl.sum()+fl[use].sum())/fl.sum())),actual_serving_not_done=True,calibration_feasible=bool(options),constant_joint_control_must_be_reported=True,confirmation_records_used=False)
        atomic(folder/'RESULTS.json',out);results[family]=out;print(json.dumps(dict(family=family,result=out)),flush=True)
        for p,r,s in zip(cp,cr,scores):atomic(HERE/'calibration'/family/p.name,dict(id=r['id'],continue_full=bool(s>threshold or not r['eligible']),value=float(s)))
    atomic(HERE/'DEVELOPMENT_SCREEN.json',dict(models=results,verified_cost_quality_success=False,confirmation_outcomes_used=False))
if __name__=='__main__':main()
