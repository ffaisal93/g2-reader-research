"""FIT-grouped selection for the safe-exit tail, with no new generations."""
import hashlib,itertools,json,time
from pathlib import Path
import joblib,numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
from systems.b159_native_refinement_value.collect import HERE as PREVIOUS,SOURCE,ROOT
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b158_native_continuation_value.report import screen,KEYS
HERE=ROOT/'experiments/b165_tail_risk_value'

def candidates():
    for balanced,c in itertools.product([False,True],[.001,.01,.1,1.,10.]):
        yield dict(kind='linear',balanced=balanced,C=c)
    for balanced,depth,leaf,l2 in itertools.product([False,True],[2,3],[10,20],[1.,10.]):
        yield dict(kind='tree',balanced=balanced,max_depth=depth,min_samples_leaf=leaf,l2_regularization=l2)

def fit(x,y,cfg):
    if cfg['kind']=='linear':
        scale=StandardScaler().fit(x);model=LogisticRegression(C=cfg['C'],solver='liblinear',max_iter=3000,random_state=165);z=scale.transform(x)
    else:
        scale=None;z=x
        model=HistGradientBoostingClassifier(max_iter=100,learning_rate=.1,max_bins=63,max_depth=cfg['max_depth'],
            min_samples_leaf=cfg['min_samples_leaf'],l2_regularization=cfg['l2_regularization'],early_stopping=False,random_state=165)
    weight=np.asarray([len(y)/(2*int((y==v).sum())) for v in y]) if cfg['balanced'] else None
    model.fit(z,y,sample_weight=weight);return dict(scale=scale,model=model)

def predict(bundle,x):
    return bundle['model'].predict_proba(bundle['scale'].transform(x) if bundle['scale'] is not None else x)[:,1]

def safe_coverage(y,prob,roots,qids):
    accepted=np.zeros(len(y),dtype=bool)
    for root in sorted(set(roots)):
        local=roots==root;bad=-prob[local & (y==1)];boundary=float(bad.max()) if len(bad) else -float('inf')
        accepted|=local & (-prob>boundary)
    assert not (accepted & (y==1)).any()
    return len(set(qids[accepted]))/len(set(qids))

def select(x,y,groups,roots,qids):
    folds=list(GroupKFold(5).split(x,y,groups));trials=[]
    for cfg in candidates():
        coverage=[];loss=[]
        for train,valid in folds:
            bundle=fit(x[train],y[train],cfg);p=predict(bundle,x[valid])
            coverage.append(safe_coverage(y[valid],p,roots[valid],qids[valid]));loss.append(float(log_loss(y[valid],p,labels=[0,1])))
        trials.append(dict(configuration=cfg,fit_cv_safe_question_coverage=float(np.mean(coverage)),fit_cv_log_loss=float(np.mean(loss))))
    # Prefer a linear head in an exact tie; use no CAL/TEST labels to choose.
    best=max(trials,key=lambda t:(t['fit_cv_safe_question_coverage'],-t['fit_cv_log_loss'],t['configuration']['kind']=='linear'))
    return fit(x,y,best['configuration']),trials,best

def main():
    oldmap=json.loads((SOURCE/'teacher/MAP.json').read_text());fullmap=json.loads((PREVIOUS/'teacher/MAP.json').read_text())
    calroot=ROOT/'experiments/b158_native_continuation_value';calmap=json.loads((calroot/'teacher/MAP.json').read_text());result={}
    atomic(HERE/'EXPERIMENT_SPEC.json',dict(hypothesis='Optimize classifier selection for the low-harm acceptance tail; allow nonlinear metadata interactions.',
        same_fit_question_pool=512,same_observable_metadata_dimensions=11,new_generations=0,new_teacher_labels=0,online_model_forwards=0,
        candidates=26,folds='5-fold target-paper-grouped FIT only',selection='Highest question-level safe-exit coverage before the first harmful validation score, per root; ties use log loss then linear simplicity.',
        validation_fold_thresholds_used_only_to_score_hyperparameters=True,calibration_not_used_for_weight_updates_or_estimator_selection=True,
        fresh_confirmation_used=False,success_demonstrated=False))
    for family in ['q3','q35','gemma4_e4b']:
        xs=[];ys=[];groups=[];roots=[];qids=[]
        for path in sorted((PREVIOUS/'features/fit'/family).glob('*.json')):
            r=json.loads(path.read_text())
            if not r['eligible']:continue
            qid=r['question_id'];m=oldmap['fit::'+family+'::'+r['prefix']+'::'+qid]
            before=json.loads((SOURCE/'teacher/primary'/(m['primary']+'.json')).read_text())['judge'];after=json.loads((PREVIOUS/'teacher/primary'/(fullmap[family+'::'+qid]+'.json')).read_text())['judge']
            xs.append(np.load(path.with_suffix('.npz'))['x'][-11:]);ys.append(int(any(int(after[k])>int(before[k]) for k in KEYS)))
            groups.append(r['source_group_id']);roots.append(r['prefix']);qids.append(qid)
        tick=time.perf_counter();bundle,trials,best=select(np.asarray(xs),np.asarray(ys),np.asarray(groups),np.asarray(roots),np.asarray(qids))
        dest=HERE/'heads'/family;dest.mkdir(parents=True,exist_ok=True);joblib.dump(bundle,dest/'value.joblib')
        atomic(dest/'TRAINING_RESULT.json',dict(fit_states=len(ys),fit_groups=len(set(groups)),selected=best,trials=trials,fit_only=True,seconds=time.perf_counter()-tick))
        rows=read(SOURCE/'data'/(family+'_calibration.jsonl'));values={}
        for r in rows:
            stem=hashlib.sha256(r['id'].encode()).hexdigest();path=PREVIOUS/'features/calibration'/family/(stem+'.json');meta=json.loads(path.read_text())
            policy=dict(logit_margin=-1e30,gpu_seconds=0.,wall_seconds=0.,input_tokens=0)
            if meta['eligible']:
                x=np.load(path.with_suffix('.npz'))['x'][-11:].astype(float);tick=time.perf_counter();policy.update(logit_margin=-float(predict(bundle,x[None])[0]),wall_seconds=time.perf_counter()-tick)
            values[r['id']]=dict(id=r['id'],eligible=meta['eligible'],policy=policy);atomic(HERE/'calibration'/family/(stem+'.json'),values[r['id']])
        refs={r['id']:r for r in [json.loads(p.read_text()) for p in (calroot/'reference'/family).glob('*.json')]}
        full={qid:[int(json.loads((calroot/'teacher/primary'/(calmap[family+'::'+qid]+'.json')).read_text())['judge'][k]) for k in KEYS] for qid in refs}
        result[family]=screen(rows,values,refs,full);atomic(dest/'CALIBRATION.json',result[family]);print(json.dumps(dict(family=family,estimator=best['configuration'],development_exits=result[family]['best']['exits'])),flush=True)
    atomic(HERE/'RESULTS.json',dict(models=result,success_demonstrated=False,requires_actual_serving=True,fresh_confirmation_used=False))

if __name__=='__main__':main()
