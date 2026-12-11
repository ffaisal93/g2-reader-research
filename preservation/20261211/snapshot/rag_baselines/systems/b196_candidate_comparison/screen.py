"""Training-only, source-grouped CPU comparison of actual candidate answers.

Frozen feature grid and zero switch boundary; CAL is a development screen.
The earlier 200 confirmation questions are deliberately never loaded here.
"""
import json,time,hashlib,re
from pathlib import Path
import numpy as np
import joblib
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from systems.b191_joint_first_value.collect import ROOT,SOURCE,HERE as BANK
from systems.b176_retrieval_support_value.run import support
from systems.b156_native_source_clean_policy.native import read,atomic

HERE=ROOT/'experiments/b196_candidate_comparison'
KEYS=['correct','factually_correct','complete']
HASH=HashingVectorizer(n_features=8192,ngram_range=(1,2),alternate_sign=False,norm='l2')

def features(row,a,b):
    v=[]
    for answer in [a,b]:
        for chunks in [row['original_chunks'],row['policy_chunks']]:
            v.extend(support(dict(row,original_chunks=chunks),answer) if len(chunks)>=2 else np.zeros(24))
        v.extend([len(answer),len(answer.split()),len(set(re.findall(r'\d+(?:\.\d+)?',answer)))])
    aa=set(a.lower().split());bb=set(b.lower().split())
    v.extend([len(aa&bb)/max(1,len(aa)),len(aa&bb)/max(1,len(bb)),a.strip()==b.strip(),len(b)/max(1,len(a))])
    return np.asarray(v,dtype=float)

def load(split,family,mapping):
    source={r['id']:r for r in read(SOURCE/'splits'/split/'generation.jsonl')}
    paths=sorted((BANK/'states'/split/family).glob('*.json'))
    records=[json.loads(p.read_text()) for p in paths]
    nums=[];texts=[[],[],[]];grades=[]
    for r in records:
        row=source[r['id']];a=r['joint_answer'];b=r['reference_answer']
        v=features(row,a,b)
        poison=dict(row,document_id='POISON',reference_answer='POISON',source_group_id='POISON')
        assert np.array_equal(v,features(poison,a,b))
        nums.append(v)
        for dest,value in zip(texts,[row['question'],a,b]):dest.append(value)
        g=[]
        for arm in ['joint','full']:
            uid=mapping[split+'::'+family+'::'+arm+'::'+r['id']]
            judge=json.loads((BANK/'teacher/primary'/(uid+'.json')).read_text())['judge']
            g.append([int(judge[k]) for k in KEYS])
        if not b.strip():g[1]=g[0]
        grades.append(g)
    hashed=sparse.hstack([HASH.transform(t) for t in texts],format='csr')
    return records,np.asarray(nums),hashed,np.asarray(grades)

def train(n,t,y,kind,alpha):
    scaler=StandardScaler().fit(n);z=sparse.csr_matrix(scaler.transform(n))
    if kind=='text_support':z=sparse.hstack([z,t],format='csr')
    model=Ridge(alpha=alpha,solver='lsqr').fit(z,y)
    return dict(scaler=scaler,model=model,kind=kind,alpha=alpha)

def predict(bundle,n,t):
    z=sparse.csr_matrix(bundle['scaler'].transform(n))
    if bundle['kind']=='text_support':z=sparse.hstack([z,t],format='csr')
    return bundle['model'].predict(z)

def main():
    HERE.mkdir(exist_ok=True)
    atomic(HERE/'PROTOCOL.json',dict(created_unix=time.time(),training_questions=512,calibration_questions=128,
        confirmation_loaded=False,old_confirmation_already_unblinded=True,new_independent_confirmation_required=True,
        feature_grid=['support','text_support'],ridge_alphas=[1,10,100],selection='Five-fold FIT paper-grouped signed three-metric MSE',
        switch_rule='mean predicted(full quality minus joint quality)>0, otherwise retain joint',
        online_teacher=False,online_extra_llm_calls=0,raw_source_identifiers_encoded=False))
    mapping=json.loads((BANK/'teacher/MAP.json').read_text());results={}
    for family in ['q3','q35']:
        records,n,t,g=load('fit',family,mapping);y=g[:,1]-g[:,0];groups=[r['source_group_id'] for r in records]
        trials=[];oof={}
        for kind in ['support','text_support']:
            for alpha in [1.,10.,100.]:
                p=np.zeros_like(y,dtype=float)
                for tr,va in GroupKFold(5).split(n,y,groups):
                    p[va]=predict(train(n[tr],t[tr],y[tr],kind,alpha),n[va],t[va])
                mse=float(np.mean((p-y)**2));trials.append(dict(kind=kind,alpha=alpha,mse=mse));oof[(kind,alpha)]=p
        best=min(trials,key=lambda c:c['mse']);bundle=train(n,t,y,best['kind'],best['alpha'])
        folder=HERE/family;folder.mkdir(exist_ok=True);joblib.dump(bundle,folder/'comparison.joblib')
        np.savez_compressed(folder/'FIT_OOF.npz',prediction=oof[(best['kind'],best['alpha'])],grades=g,ids=np.asarray([r['id'] for r in records]))
        cr,cn,ct,cg=load('calibration',family,mapping)
        start=time.perf_counter();p=predict(bundle,cn,ct);elapsed=time.perf_counter()-start
        use=(p.mean(1)>0)&np.asarray([bool(r['reference_answer'].strip()) for r in cr]);v=np.where(use[:,None],cg[:,1],cg[:,0])
        result=dict(selected=best,trials=trials,joint_quality_percent=(cg[:,0].mean(0)*100).tolist(),
            full_quality_percent=(cg[:,1].mean(0)*100).tolist(),comparison_quality_percent=(v.mean(0)*100).tolist(),
            switches_to_full=int(use.sum()),delta_vs_joint_counts=(v-cg[:,0]).sum(0).tolist(),
            delta_vs_full_counts=(v-cg[:,1]).sum(0).tolist(),batch_prediction_ms_per_question=elapsed*1000/len(cr),
            calibration_only=True,verified_cost_quality_win=False)
        np.savez_compressed(folder/'CAL.npz',prediction=p,grades=cg,use=use,ids=np.asarray([r['id'] for r in cr]))
        atomic(folder/'RESULTS.json',result);results[family]=result;print(json.dumps(dict(family=family,**result)),flush=True)
    atomic(HERE/'RESULTS.json',results)

if __name__=='__main__':main()
