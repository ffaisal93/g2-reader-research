"""CPU-only screen of aggregate-quality-budget calibration, with source holdouts.

Uses the original predeclared 1pp per-metric point tolerance, not a new quality
objective. Existing B159 weights and running serving thresholds are untouched.
All cost values here remain undispatched-work forecasts, never actual savings.
"""
import hashlib,itertools,json
import numpy as np
from sklearn.model_selection import GroupKFold
from systems.b159_native_refinement_value.collect import ROOT,SOURCE,HERE as VALUE
from systems.b158_native_continuation_value.report import unstarted_gpu_forecast,KEYS
from systems.b156_native_source_clean_policy.native import read,atomic
HERE=ROOT/'experiments/b166_quality_budget_calibration'

def outcomes(scores,delta,cost,eligible,order,thresholds,indices):
    allowed=eligible[indices] & (scores[indices]>=np.asarray(thresholds)[None,:])
    choices=np.full(len(indices),-1,dtype=int)
    for k in range(scores.shape[1]):
        roots=order[indices,k];take=(choices<0)&allowed[np.arange(len(indices)),roots]
        choices[take]=roots[take]
    selected=choices>=0;ids=indices[selected];roots=choices[selected]
    return delta[ids,roots].sum(0),float(cost[ids,roots].sum()),int(selected.sum()),choices

def fit(scores,delta,cost,eligible,order,indices):
    thresholds=[]
    for root in range(scores.shape[1]):
        local=scores[indices,root][eligible[indices,root]]
        thresholds.append([1e30]+sorted(set(local.tolist()),reverse=True))
    best=None
    for point in itertools.product(*thresholds):
        d,c,n,_=outcomes(scores,delta,cost,eligible,order,point,indices)
        if not (d>=-.01*len(indices)-1e-9).all():continue
        objective=(c,n,sum(t>=1e29 for t in point))
        if best is None or objective>best[0]:best=(objective,point,d)
    return best[1],best[2]

def main():
    reference=ROOT/'experiments/b158_native_continuation_value'
    fullmap=json.loads((reference/'teacher/MAP.json').read_text());models={}
    for family in ['q3','q35','gemma4_e4b']:
        head=json.loads((VALUE/'calibrated'/family/'selected.json').read_text());assert head['feature_kind']=='metadata'
        rows=read(SOURCE/'data'/(family+'_calibration.jsonl'))
        qids=sorted({r['question_id'] for r in rows});roots=sorted({r['prefix'] for r in rows});n=len(qids);assert n==128
        by={(r['question_id'],r['prefix']):r for r in rows}
        generation={r['id']:r for r in read(SOURCE/'splits/calibration/generation.jsonl')}
        groups=np.array([generation[q]['source_group_id'] for q in qids])
        scores=np.zeros((n,len(roots)));delta=np.zeros((n,len(roots),3),dtype=int);cost=np.zeros_like(scores);eligible=np.zeros_like(scores,dtype=bool);order=np.zeros_like(scores,dtype=int)
        for i,qid in enumerate(qids):
            ref=json.loads((reference/'reference'/family/(hashlib.sha256(qid.encode()).hexdigest()+'.json')).read_text())['reference']
            full=json.loads((reference/'teacher/primary'/(fullmap[family+'::'+qid]+'.json')).read_text())['judge']
            for j,root in enumerate(roots):
                row=by[qid,root];v=json.loads((VALUE/'calibration_metadata'/family/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json')).read_text())
                scores[i,j]=v['policy']['logit_margin'];eligible[i,j]=v.get('eligible',True) and bool(row['draft'].strip())
                delta[i,j]=np.asarray(row['primary_score'])-np.asarray([int(full[k]) for k in KEYS])
                cost[i,j]=unstarted_gpu_forecast(ref,root)
            order[i]=sorted(range(len(roots)),key=lambda j:(ref['root_answer_ready_seconds'][roots[j]],roots[j]!='visual'))
        oof_delta=np.zeros(3,dtype=int);oof_cost=0.;oof_exits=0;folds=[]
        for train,valid in GroupKFold(5).split(scores,groups=groups):
            assert not set(groups[train])&set(groups[valid])
            point,d=fit(scores,delta,cost,eligible,order,train)
            vd,vc,vn,_=outcomes(scores,delta,cost,eligible,order,point,valid)
            oof_delta+=vd;oof_cost+=vc;oof_exits+=vn
            folds.append(dict(train_questions=len(train),heldout_questions=len(valid),thresholds=dict(zip(roots,point)),train_delta_counts=d.tolist(),heldout_delta_counts=vd.tolist(),heldout_exits=vn))
        point,d=fit(scores,delta,cost,eligible,order,np.arange(n));_,c,num,_=outcomes(scores,delta,cost,eligible,order,point,np.arange(n))
        models[family]=dict(full_calibration_thresholds=dict(zip(roots,point)),full_calibration_delta_counts=d.tolist(),full_calibration_exits=num,
            full_calibration_unstarted_gpu_forecast_seconds=c,source_heldout_delta_counts=oof_delta.tolist(),source_heldout_delta_pp=(100*oof_delta/n).tolist(),
            source_heldout_exits=oof_exits,source_heldout_unstarted_gpu_forecast_seconds=oof_cost,
            source_heldout_point_quality_target_met=bool((100*oof_delta/n>=-1).all()),folds=folds)
        print(json.dumps(dict(family=family,full_exits=num,source_heldout_exits=oof_exits,source_heldout_delta_counts=oof_delta.tolist())),flush=True)
    atomic(HERE/'RESULTS.json',dict(models=models,metric_order=KEYS,quality_budget_pp=1.,no_weight_updates=True,
        no_new_answers_or_teacher_calls=True,serving_heads_unchanged=True,confirmation_used=False,
        actual_cost_or_success_demonstrated=False,scope='Development-only threshold cross-validation. Fixed FIT-trained B159 metadata weights; each threshold fitted without its source-heldout questions. Retrieved contexts may overlap within development.',
        selection_rule='Maximize strictly undispatched-work forecast subject to each aggregate primary metric remaining within the original1pp tolerance. Source-heldout quality is a screening check, not independent confirmation.'))

if __name__=='__main__':main()
