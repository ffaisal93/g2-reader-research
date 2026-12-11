"""Fit on source-group development outcomes; freeze before confirmation scoring."""
import argparse,hashlib,json,time
from pathlib import Path
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import ExtraTreesRegressor
from systems.b138_state_aware_cascade.runner import EXP,atomic
from systems.b138_state_aware_cascade.signals import pack
from systems.b138_state_aware_cascade.canonical import key
ARMS=['direct','text_repair','full','fusion','b116_visual','b108_priority'];KEYS=['correct','factually_correct','complete']
FIXED_COST={'direct':1.,'text_repair':2.,'full':6.,'fusion':3.,'b116_visual':5.,'b108_priority':6.}
CASCADE_COST={**FIXED_COST,'fusion':4.}

def features(family,rows):
    values=[];lookup={r['id']:r for r in map(json.loads,(EXP/'data/generation.jsonl').read_text().splitlines())}
    for r in rows:
        p=EXP/'evaluation'/family/'features'/(hashlib.sha256(r['id'].encode()).hexdigest()+'.npz')
        z=np.load(p);state=json.loads((p.parent.parent/'stages'/p.with_suffix('.json').name).read_text())
        values.append(pack(z['uncertainty'],z['hidden'],r['question'],state['direct'],lookup[r['id']]['original_chunks']))
    return np.asarray(values)

def labels(family,rows):
    # No confirmation file is opened here. Missing or ambiguous records fail closed.
    assert all(r['cascade_split']!='confirmation' for r in rows)
    out=[]
    for r in rows:
        row=[]
        for arm in ARMS:
            pred=EXP/'evaluation'/family/arm/'records'/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')
            text=json.loads(pred.read_text())['answer'];p=EXP/'canonical/judgments'/('anonymous__'+key(r['id'],text)+'.json')
            value=json.loads(p.read_text())['judge'];assert all(type(value[k]) is bool for k in KEYS)
            nonempty=bool(text.strip())
            row.append([float(value[k]) if nonempty else 0. for k in KEYS])
        out.append(row)
    return np.asarray(out)

def select(pred,stop_margin,repair_margin):
    # Scores are estimated utility gains relative to FULL. Buy cheaper actions only
    # when their estimated benefit meets a calibrated margin against that fallback.
    choice=np.full(len(pred),2,dtype=int)
    choice[pred[:,1]>=repair_margin]=1
    choice[pred[:,0]>=stop_margin]=0
    return choice

def fit_head(x,y,kind,alpha):
    if kind=='context_tree':return ExtraTreesRegressor(n_estimators=128,max_depth=4,min_samples_leaf=8,max_features=.7,random_state=138,n_jobs=4).fit(x[:,:38],y)
    if kind=='state_probe':return make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(x,y)
    if kind=='uncertainty':x=x[:,:25]
    elif kind=='uncertainty_context':x=x[:,:38]
    model=make_pipeline(StandardScaler(),PCA(n_components=min(16,len(x)-2,x.shape[1]),random_state=138),Ridge(alpha=alpha))
    return model.fit(x,y)

def predict(model,x,kind):return model.predict(x[:,:25] if kind=='uncertainty' else x[:,:38] if kind in ['uncertainty_context','context_tree'] else x)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--provisional',action='store_true');args=parser.parse_args()
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=4)
    ready=EXP/'frozen/READY.json'
    if ready.exists():raise RuntimeError('Already frozen: refuse to change policy after confirmation')
    rows=[json.loads(l) for l in (EXP/'data/questions.jsonl').open()]
    fit=[r for r in rows if r['cascade_split']=='fit'];cal=[r for r in rows if r['cascade_split']=='calibration']
    omitted=[]
    if args.provisional:
        def complete(r):
            for family in ['q3','q35','gemma4_e4b']:
                for arm in ARMS:
                    path=EXP/'evaluation'/family/arm/'records'/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json');v=json.loads(path.read_text())
                    if not (EXP/'canonical/judgments'/('anonymous__'+key(r['id'],v['answer'])+'.json')).exists():return False
            return True
        omitted=[r['id'] for r in fit+cal if not complete(r)];fit=[r for r in fit if r['id'] not in omitted];cal=[r for r in cal if r['id'] not in omitted]
    summaries={}
    for family in ['q3','q35','gemma4_e4b']:
        x=features(family,fit);xc=features(family,cal);y=labels(family,fit);yc=labels(family,cal)
        strongest_cal_strict=max(yc[:,j,0].mean() for j in range(2,len(ARMS)));strongest_cal_average=max(yc[:,j,:].mean() for j in range(2,len(ARMS)))
        fallback=max(range(2,len(ARMS)),key=lambda j:(y[:,j,0].mean(),y[:,j,:].mean(),-FIXED_COST[ARMS[j]]))
        arms=['direct','text_repair',ARMS[fallback]];cost=np.array([1.,2.,CASCADE_COST[arms[2]]])
        y=y[:,[0,1,fallback],:];yc=yc[:,[0,1,fallback],:]
        # Predict strict-correctness gain directly; do not invent reward weights.
        # Factuality/completeness remain an explicit calibration quality constraint.
        utility=y[:,:,0];target=utility[:,:2]-utility[:,2,None]
        groups=[r['source_group_id'] for r in fit];candidates=[];candidate_rows=[];calibration_rows=[];margins=[-.2,-.1,-.05,0.,.05,.1,.2,.4,10.]
        for kind in ['uncertainty','uncertainty_context','state_uncertainty_context','state_probe','context_tree']:
            for alpha in ([0.] if kind=='context_tree' else [10.,100.,1000.]):
                oof=np.zeros_like(target)
                for tr,va in GroupKFold(n_splits=4).split(x,groups=groups):
                    model=fit_head(x[tr],target[tr],kind,alpha);oof[va]=predict(model,x[va],kind)
                cv_points=[];cv_full=y[:,2,:].mean(0)
                for margin in margins:
                    selected=select(oof,margin,margin);scores=y[np.arange(len(fit)),selected,:].mean(0)
                    if scores[0]>=cv_full[0]-.01 and scores.mean()>=cv_full.mean()-.01:cv_points.append((float(cost[selected].mean()),-float(scores[0]),-float(scores.mean())))
                point=min(cv_points) if cv_points else (float(cost[2]),-float(cv_full[0]),-float(cv_full.mean()))
                candidates.append((*point,float(np.mean((oof-target)**2)),kind,alpha))
                candidate_rows.append({'kind':kind,'alpha':alpha,'cv_logical_calls':point[0],'cv_strict':-point[1],'cv_average':-point[2],'cv_mse':float(np.mean((oof-target)**2))})
        cv_calls,_,_,loss,kind,alpha=min(candidates);model=fit_head(x,target,kind,alpha);pc=predict(model,xc,kind)
        baseline=yc[:,2,:].mean(0);choices=[]
        for stop,repair in [(v,v) for v in margins]:
            route=select(pc,stop,repair);scores=yc[np.arange(len(cal)),route,:].mean(0)
            feasible=scores[0]>=strongest_cal_strict-.01 and scores.mean()>=strongest_cal_average-.01
            calibration_rows.append({'shared_margin':stop,'logical_calls':float(cost[route].mean()),'strict_factual_complete':scores.tolist(),'feasible_against_strongest_calibration_controls':bool(feasible),'routes':{arm:int(sum(route==i)) for i,arm in enumerate(arms)}})
            if feasible:choices.append((float(cost[route].mean()),-float(scores[0]),-float(scores.mean()),stop,repair,route,scores))
        if choices:best=min(choices,key=lambda v:v[:5])
        else:best=(float(cost[2]),-float(baseline[0]),-float(baseline.mean()),10.,10.,np.full(len(cal),2,dtype=int),baseline)
        calls,_,_,stop,repair,route,scores=best
        dest=EXP/('provisional_heads' if args.provisional else 'frozen')/family;dest.mkdir(parents=True,exist_ok=True)
        joblib.dump({'model':model,'kind':kind,'alpha':alpha,'stop_margin':stop,'repair_margin':repair,'arms':arms,'feature_version':'samepass-rawlogits-v1'},dest/'head.joblib')
        summary={'family':family,'fit':len(fit),'calibration':len(cal),'fallback':arms[2],'fallback_chosen_on':'source-group fitting split only; strict then three-metric mean then lower cost','kind':kind,'alpha':alpha,'group_cv_mse':loss,'stop_margin':stop,'repair_margin':repair,'shared_margin_to_limit_calibration_search':True,'calibration_full_metrics':baseline.tolist(),'calibration_routed_metrics':scores.tolist(),'calibration_logical_calls':calls,'calibration_routes':{arm:int(sum(route==i)) for i,arm in enumerate(arms)},'confirmation_used':False,'latency_claim':'none; logical calls do not measure latency','trained_from_actual_HF_drafts':True,'selection_candidates':len(candidates),'calibration_threshold_pairs':len(margins)}
        summaries[family]=summary
        summary.update({'selection_objective':'source-group OOF quality-constrained routing cost; prediction MSE is only a tie-breaker','group_cv_logical_calls':cv_calls,'strongest_calibration_strict':float(strongest_cal_strict),'strongest_calibration_average':float(strongest_cal_average),'promising_before_confirmation':bool(choices and calls<FIXED_COST[arms[2]])})
        atomic(dest/'POLICY.json',summary)
        atomic(dest/'MODEL_SELECTION.json',{'grouped_cross_validation':candidate_rows,'calibration_frontier':calibration_rows,'selection_order':['lowest feasible grouped-CV routing cost','highest strict score','highest average','lowest gain-prediction MSE'],'confirmation_used':False})
    code=Path(__file__).parent
    if args.provisional:
        atomic(EXP/'PROVISIONAL_DEVELOPMENT.json',{'models':summaries,'provisional_only':True,'omitted_ungraded_question_ids':omitted,'omission_reason':'missing teacher label, not model quality; final fitting must retain all160/64 rows','confirmation_labels_read':False});print(json.dumps(summaries,indent=2));return
    if not all(v['promising_before_confirmation'] for v in summaries.values()):
        atomic(EXP/'DEVELOPMENT_NOT_PROMISING.json',{'models':summaries,'action':'Expand or improve training using development sources; do not spend the reserved96 confirmation labels on an unpromising gate','confirmation_labels_read':False});print(json.dumps(summaries,indent=2));return
    atomic(ready,{'frozen_at_unix':time.time(),'models':summaries,'source_question_hash':hashlib.sha256((EXP/'data/questions.jsonl').read_bytes()).hexdigest(),'grading_protocol':'route/model blind; one grade per identical question/answer pair across all models','implementation_hashes':{f:hashlib.sha256((code/f).read_bytes()).hexdigest() for f in ['learn.py','signals.py','runner.py','rollout.py','benchmark.py','canonical.py']},'confirmation_labels_read':False})
    print(json.dumps(summaries,indent=2))
if __name__=='__main__':main()
