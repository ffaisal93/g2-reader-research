"""Can the first prompt hidden state predict the existing LOCATE action?

Only the first third of cached hidden is used: final prompt token, before any
answer token. Decoder-tail statistics and generated answers are excluded.
"""
import hashlib,json,time
import joblib,numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from systems.b204_speculative_page_selection.train import ROOT,SOURCE,BANK,load as observed
from systems.b156_native_source_clean_policy.native import atomic
HERE=ROOT/'experiments/b205_prefill_page_probe'

def hidden(split,family):
    values=[]
    for p in sorted((BANK/'states'/split/family).glob('*.npz')):
        with np.load(p) as z:
            h=z['hidden'];assert len(h)%3==0;values.append(h[:len(h)//3])
    return np.asarray(values,dtype=float)

def fit(h,x,y,kind,c):
    hs=StandardScaler().fit(h);pca=PCA(n_components=32,svd_solver='randomized',random_state=205).fit(hs.transform(h));v=pca.transform(hs.transform(h));xs=None
    if kind=='prefill_observed':xs=StandardScaler().fit(x);v=np.concatenate([v,xs.transform(x)],axis=1)
    models=[]
    for i in range(5):
        target=(y>>i)&1
        if len(np.unique(target))==1:models.append(float(target[0]))
        else:models.append(LogisticRegression(C=c,max_iter=1000).fit(v,target))
    return dict(hs=hs,pca=pca,xs=xs,models=models,kind=kind)

def predict(b,h,x):
    v=b['pca'].transform(b['hs'].transform(h))
    if b['xs'] is not None:v=np.concatenate([v,b['xs'].transform(x)],axis=1)
    return np.stack([np.full(len(v),m) if isinstance(m,float) else m.predict_proba(v)[:,1] for m in b['models']],axis=1)

def actions(prob):
    bits=prob>=.5
    for i in np.where(~bits.any(1))[0]:bits[i,prob[i].argmax()]=True
    masks=(bits*(1<<np.arange(5))).sum(1);confidence=np.min(np.where(bits,prob,1-prob),axis=1)
    return masks,confidence

def main():
    atomic(HERE/'PROTOCOL.json',dict(created_unix=time.time(),features='First prompt hidden vector only, optionally pre-draft question/retrieval/page-text features.',forbidden='Post-decoding vectors, answer length, answer tokens, future answers and target paper identifiers.',target='Actual existing SEARCH+LOCATE page subset from source-clean FIT',
        learner='Five independent regularized logistic page-inclusion probes with within-fold PCA32',C_grid=[.1,1.,10.],selection='FIT paper-grouped exact subset accuracy, ties Brier loss',
        acceptance='CAL confidence threshold maximizing zero-error exact-subset coverage',confirmation_used=False,online_additional_LM_forwards=0,
        runtime_hypothesis='Keep the original planner running speculatively; cancel its remaining SEARCH/LOCATE work only after a confident prefill page prediction. Late predictions never restart grounding.',timing_not_yet_measured=True))
    results={}
    for family in ['q3','q35']:
        x,y,groups,ids=observed('fit',family);cx,cy,cgroups,cids=observed('calibration',family);h=hidden('fit',family);ch=hidden('calibration',family);assert len(h)==512 and len(ch)==128
        trials=[]
        for kind in ['prefill','prefill_observed']:
            for c in [.1,1.,10.]:
                p=np.zeros((len(y),5))
                for tr,va in GroupKFold(5).split(h,y,groups):p[va]=predict(fit(h[tr],x[tr],y[tr],kind,c),h[va],x[va])
                a,_=actions(p);target=(y[:,None]>>np.arange(5))&1
                trials.append(dict(kind=kind,C=c,accuracy=float(np.mean(a==y)),brier=float(np.mean((p-target)**2))))
        best=max(trials,key=lambda r:(r['accuracy'],-r['brier']));model=fit(h,x,y,best['kind'],best['C']);prob=predict(model,ch,cx);pred,confidence=actions(prob);order=np.argsort(-confidence,kind='stable');eligible=[]
        for n in range(129):
            if 0<n<128 and confidence[order[n-1]]==confidence[order[n]]:continue
            if np.all(pred[order[:n]]==cy[order[:n]]):eligible.append(n)
        n=max(eligible);tau=float((confidence[order[n-1]]+confidence[order[n]])/2) if 0<n<128 else (1.000001 if n==0 else -1.)
        accepted=confidence>tau;out=dict(learner=best,trials=trials,calibration_exact_action_accuracy=float(np.mean(pred==cy)),accepted_cases=int(accepted.sum()),accepted_action_errors=int((pred[accepted]!=cy[accepted]).sum()),threshold=tau,
            confirmation_used=False,actual_pipeline_not_measured=True,zero_observed_errors_not_population_guarantee=True)
        folder=HERE/family;folder.mkdir(exist_ok=True);joblib.dump(dict(bundle=model,threshold=tau),folder/'selector.joblib');np.savez_compressed(folder/'CAL.npz',ids=np.asarray(cids),truth=cy,prediction=pred,confidence=confidence,accepted=accepted)
        atomic(folder/'RESULTS.json',out);results[family]=out;print(json.dumps(dict(family=family,**out)),flush=True)
    atomic(HERE/'RESULTS.json',dict(models=results,verified_success=False,confirmation_used=False))

if __name__=='__main__':main()
