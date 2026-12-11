"""Empirically protect a TRAIN-chosen default using nested source CV.

Inspired by baseline-protected policy improvement, without claiming that RL
guarantees transfer to this small, development-only document-QA experiment.
"""
import hashlib,json
import numpy as np
from sklearn.model_selection import GroupKFold
from systems.b280_antisymmetric_source_probe.collect import HERE as FEATURES,DATA
from systems.b280_antisymmetric_source_probe.learn import groups
from systems.b276_unanchored_cached_choice.run import FAMILIES
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
HERE=ROOT/'experiments/b281_baseline_protected_source_probe'
ALPHAS=[.01,.1,1.,10.,100.,1000.]

def main():
    result={}
    for family in FAMILIES:
        rows=read(DATA/'data'/(family+'.jsonl'));blocks={k:[] for k in ['middle','late','final']}
        for r in rows:
            path=FEATURES/'features'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.npz')
            with np.load(path) as v:
                for k in blocks:blocks[k].append(v[k][0].astype('float64')-v[k][1].astype('float64'))
        blocks={k:np.asarray(v) for k,v in blocks.items()};fit=np.flatnonzero([r['split']=='fit' for r in rows]);native=np.asarray([r['native'] for r in rows]);check=np.asarray([r['split']=='check' for r in rows]);j=np.asarray([r['quality']['joint'] for r in rows]);t=np.asarray([r['quality']['text'] for r in rows]);y=t-j;role=native.astype('float64')[:,None]
        def features(train,test):
            scales=[max(1e-8,float(np.sqrt(np.square(v[train]).sum(1).mean()))) for v in blocks.values()]
            return tuple(np.concatenate([v[part]/scale for v,scale in zip(blocks.values(),scales)]+[role[part]],1) for part in [train,test])
        def predict(train,test,alpha):
            a,b=features(train,test);coef=a.T@np.linalg.solve(a@a.T+alpha*np.eye(len(a)),y[train]);return b@coef
        def select_alpha(indices):
            g=groups([rows[i] for i in indices]);splits=list(GroupKFold(n_splits=min(3,len(set(g)))).split(indices,groups=g));losses=[]
            for alpha in ALPHAS:
                p=np.empty_like(y[indices],dtype='float64')
                for a,b in splits:p[b]=predict(indices[a],indices[b],alpha)
                losses.append((float(np.square(p-y[indices]).mean()),-alpha,alpha))
            return min(losses)[2]
        source_groups=groups([rows[i] for i in fit]);score=[];base=[];alt=[];nested=[]
        for a,b in GroupKFold(n_splits=5).split(fit,groups=source_groups):
            train,test=fit[a],fit[b];alpha=select_alpha(train);pred=predict(train,test,alpha);default_text=y[train[native[train]]].mean()>0;nested.append(dict(alpha=alpha,default='text' if default_text else 'joint'))
            for index,v in zip(test,pred):
                if not native[index]:continue
                score.append(float(v.mean())*(-1 if default_text else 1));base.append(t[index] if default_text else j[index]);alt.append(j[index] if default_text else t[index])
        score=np.asarray(score);base=np.asarray(base);alt=np.asarray(alt);positive=sorted(set(score[score>0].tolist()));thresholds=[0.]+[(a+b)/2 for a,b in zip(positive,positive[1:])]+([positive[-1]+1e-9] if positive else [])+[float('inf')];options=[]
        for threshold in thresholds:
            switch=score>threshold;value=np.where(switch[:,None],alt,base)
            if np.all(value.sum(0)>=base.sum(0)):options.append((int(value.sum()),-int(switch.sum()),threshold,value.sum(0).tolist()))
        chosen=max(options,key=lambda v:(v[0],v[1],v[2]));threshold=chosen[2];default_text=y[fit[native[fit]]].mean()>0
        # Reuse the original full-fit head. Check labels never choose this policy.
        decisions=json.loads((FEATURES/'heads'/family/'DECISIONS.json').read_text());pred={r['id']:np.asarray(r['predicted_delta']) for r in decisions};scores=np.asarray([pred[r['id']].mean()*(-1 if default_text else 1) for r in rows]);switch=scores>threshold;take=np.where(switch,not default_text,default_text);policy=np.where(take[:,None],t,j);baseline=t if default_text else j;values=dict(joint=j,text=t,training_default=baseline,guarded_probe=policy)
        result[family]=dict(check_cases=int(check.sum()),percent={k:(100*v[check].mean(0)).tolist() for k,v in values.items()},avg3={k:float(100*v[check].mean()) for k,v in values.items()},default='text' if default_text else 'joint',threshold=None if np.isinf(threshold) else threshold,compiled_static_default=bool(np.isinf(threshold)),check_overrides=int(switch[check].sum()),nested_fit_folds=nested,cv_baseline_counts=base.sum(0).tolist(),cv_selected_counts=chosen[3],cv_selected_overrides=-chosen[1],no_check_parameter_selection=True)
        atomic(HERE/'policies'/(family+'.json'),dict(default=result[family]['default'],override_threshold=result[family]['threshold'],static=result[family]['compiled_static_default'],head=str(FEATURES/'heads'/family/'weights.npz'),rule='Copy training-chosen default unless predicted mean advantage of the other observed answer exceeds the training-only threshold. Infinite threshold compiles to the default reader alone; no unused branch or selector is executed.',choice_source='Nested source-connected TRAIN CV; preserve all three empirical CV metrics versus cross-fitted default, then maximize equal-weight average and prefer fewer deviations.',decisions=[dict(id=r['id'],split=r['split'],choose_text=bool(take[i])) for i,r in enumerate(rows)]))
    atomic(HERE/'RESULTS.json',dict(models=result,development_hypothesis_after_B280_check=True,not_fresh_confirmation=True,no_actual_serving_or_quality_guarantee=True,baseline_protection_is_empirical_training_constraint_not_RL_theorem=True))

if __name__=='__main__':main()
