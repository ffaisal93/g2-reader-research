"""Cross-fitted comparison outcomes supervise a cheap first-stage value head.

Postselector hyperparameters come only from FIT group CV; its selected-model
OOF outcomes form stacking targets. CAL is development, not an independent test.
"""
import json,time,hashlib
import numpy as np
import joblib
from sklearn.model_selection import GroupKFold
from systems.b196_candidate_comparison.screen import HERE,BANK,ROOT
from systems.b191_joint_first_value.train import KINDS,loadx,fit,predict
from systems.b156_native_source_clean_policy.native import atomic

def main():
    out={}
    for family in ['q3','q35']:
        paths=sorted((BANK/'states/fit'/family).glob('*.json'));records=[json.loads(p.read_text()) for p in paths]
        folder=HERE/family
        with np.load(folder/'FIT_OOF.npz') as z:
            assert list(z['ids'])==[r['id'] for r in records]
            g=z['grades'];use=z['prediction'].mean(1)>0
        y=(g[:,1]-g[:,0])*use[:,None];groups=[r['source_group_id'] for r in records]
        trials=[];arrays={k:loadx(paths,k) for k in KINDS}
        for kind in KINDS:
            for alpha in [1.,10.,100.]:
                pred=np.zeros_like(y,dtype=float)
                for tr,va in GroupKFold(5).split(arrays[kind],y,groups):
                    pred[va]=predict(fit(arrays[kind][tr],y[tr],kind,alpha),arrays[kind][va])
                trials.append(dict(kind=kind,alpha=alpha,mse=float(np.mean((pred-y)**2))))
        best=min(trials,key=lambda v:v['mse']);bundle=fit(arrays[best['kind']],y,best['kind'],best['alpha']);joblib.dump(bundle,folder/'early.joblib')
        cp=sorted((BANK/'states/calibration'/family).glob('*.json'));cr=[json.loads(p.read_text()) for p in cp]
        with np.load(folder/'CAL.npz') as z:
            assert list(z['ids'])==[r['id'] for r in cr]
            cg=z['grades'];postuse=z['use'];post=np.where(postuse[:,None],cg[:,1],cg[:,0])
        scores=predict(bundle,loadx(cp,best['kind'])).mean(1);order=np.argsort(-scores,kind='stable');fc=[];fl=[];jc=[];jl=[]
        for p,r in zip(cp,cr):
            exp='b178_solver_prefill_value' if family=='q3' else 'b186_marginal_metric_value'
            base=json.loads((ROOT/'experiments'/exp/'calibration_serving'/family/p.name).read_text())['modes']['always_reference']
            fc.append(base['gpu_seconds']);fl.append(base['response_seconds'])
            exp='b188_q3_single_call_calibration' if family=='q3' else 'b187_single_call_calibration'
            j=json.loads((ROOT/'experiments'/exp/'records'/family/p.name).read_text())['arms']['joint_aligned_visual_priority']
            jc.append(j['generation_gpu_seconds']+r['generation']['feature_gpu_seconds']);jl.append(j['wall_seconds']+r['generation']['feature_seconds'])
        fc,fl,jc,jl=map(np.asarray,[fc,fl,jc,jl]);options=[]
        for n in range(129):
            if 0<n<128 and scores[order[n-1]]==scores[order[n]]:continue
            use=np.zeros(128,dtype=bool);use[order[:n]]=True
            v=np.where(use[:,None],post,cg[:,0]);delta=(v-cg[:,0]).sum(0)
            cost=jc.sum()+fc[use].sum();lat=jl.sum()+fl[use].sum()
            if (delta>=0).all() and cost<=.95*fc.sum() and lat<=.95*fl.sum():
                options.append(dict(n=n,delta=delta.tolist(),sum_gain=int(delta.sum()),gpu=float(cost),lat=float(lat)))
        chosen=max(options,key=lambda v:(v['sum_gain'],-v['gpu'])) if options else dict(n=0,delta=[0,0,0],sum_gain=0,gpu=float(jc.sum()),lat=float(jl.sum()))
        n=chosen['n'];tau=float((scores[order[n-1]]+scores[order[n]])/2) if 0<n<128 else (1e30 if n==0 else -1e30)
        use=scores>tau;v=np.where(use[:,None],post,cg[:,0])
        result=dict(configuration=best,trials=trials,threshold=tau,continue_cases=int(use.sum()),
            retained_full_answers=int((use&postuse).sum()),joint_quality_percent=(100*cg[:,0].mean(0)).tolist(),
            adaptive_quality_percent=(100*v.mean(0)).tolist(),delta_vs_joint_counts=(v-cg[:,0]).sum(0).tolist(),
            forecast_gpu_saving_vs_full_percent=100*(1-chosen['gpu']/fc.sum()),forecast_latency_saving_vs_full_percent=100*(1-chosen['lat']/fl.sum()),
            forecast_only=True,online_teacher=False,confirmation_used=False,independent_fresh_confirmation_required=True,
            stacking_note='Hyperparameters selected on FIT group CV; selected-model OOF outcomes train early head. CAL is development only.')
        atomic(folder/'CASCADE_RESULTS.json',result);out[family]=result;print(json.dumps(dict(family=family,**result)),flush=True)
    atomic(HERE/'CASCADE_RESULTS.json',out)

if __name__=='__main__':main()
