"""Cheap CPU screen: source-heldout calibration of the text-first value head.

Same original1pp per-metric point tolerance, fixed B164 FIT-trained weights.
No extra question generation, teacher calls, weight updates, or test queries.
"""
import hashlib,json
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from systems.b164_cheap_first_native.collect import HERE as CHEAP,SOURCE,ROOT
from systems.b166_quality_budget_calibration.run import fit,outcomes
from systems.b156_native_source_clean_policy.native import read,atomic
HERE=ROOT/'experiments/b169_text_value_budget'
KEYS=['correct','factually_correct','complete']

def main():
    fullroot=ROOT/'experiments/b158_native_continuation_value'
    fullmap=json.loads((fullroot/'teacher/MAP.json').read_text());cheapmap=json.loads((CHEAP/'teacher/MAP.json').read_text());models={}
    rows=read(SOURCE/'splits/calibration/generation.jsonl');n=len(rows);assert n==128
    groups=np.array([r['source_group_id'] for r in rows])
    for family in ['q3','q35','gemma4_e4b']:
        values=[];eligible=[];before=[];after=[];cost=[];cheapcost=[]
        head=json.loads((CHEAP/'calibrated'/family/'selected.json').read_text())
        for r in rows:
            qid=r['id'];stem=hashlib.sha256(qid.encode()).hexdigest()
            draft=json.loads((CHEAP/'candidates/calibration'/family/(stem+'.json')).read_text())
            v=json.loads((CHEAP/'calibration'/family/(stem+'.json')).read_text())
            b=json.loads((CHEAP/'teacher/primary'/(cheapmap['calibration::'+family+'::'+qid]+'.json')).read_text())['judge']
            a=json.loads((fullroot/'teacher/primary'/(fullmap[family+'::'+qid]+'.json')).read_text())['judge']
            ref=json.loads((fullroot/'reference'/family/(stem+'.json')).read_text())['reference']
            values.append(v['score']);eligible.append(v['eligible']);before.append([int(b[k]) for k in KEYS]);after.append([int(a[k]) for k in KEYS]);cost.append(ref['gpu_seconds'])
            cheapcost.append(draft['generation']['generation_gpu_seconds']+draft['generation'].get('feature_gpu_seconds',0.))
        scores=np.asarray(values)[:,None];eligible=np.asarray(eligible)[:,None];before=np.asarray(before);after=np.asarray(after)
        delta=(before-after)[:,None,:];cost=np.asarray(cost)[:,None];order=np.zeros((n,1),dtype=int)
        oof_delta=np.zeros(3,dtype=int);oof_saved=0.;oof_exits=0;folds=[]
        for train,valid in GroupKFold(5).split(scores,groups=groups):
            assert not set(groups[train])&set(groups[valid])
            point,td=fit(scores,delta,cost,eligible,order,train)
            vd,vc,vn,_=outcomes(scores,delta,cost,eligible,order,point,valid)
            oof_delta+=vd;oof_saved+=vc;oof_exits+=vn
            folds.append(dict(train=len(train),heldout=len(valid),margin=point[0],train_delta=td.tolist(),heldout_delta=vd.tolist(),heldout_exits=vn))
        point,d=fit(scores,delta,cost,eligible,order,np.arange(n));_,saved,exits,chosen=outcomes(scores,delta,cost,eligible,order,point,np.arange(n))
        margin=point[0]
        lower=scores[eligible & (scores<margin)]
        if margin<1e29:margin=float((margin+lower.max())/2) if len(lower) else -2.
        adaptive=after.copy();accept=chosen>=0;adaptive[accept]=before[accept]
        controls={'cheap_only':before,'nonempty_gate':np.where(eligible,before,after)}
        risky=(after>before).any(1);mask=eligible[:,0]
        auc=float(roc_auc_score(risky[mask],-scores[mask,0])) if len(set(risky[mask]))==2 else None
        potential_controls=[name for name,s in controls.items() if (s.mean(0)>=adaptive.mean(0)).all()]
        models[family]=dict(feature_set=head['feature_set'],calibration_risk_AUC=auc,full_calibration_exits=exits,margin=margin,
            full_calibration_delta_counts=d.tolist(),source_heldout_exits=oof_exits,source_heldout_delta_counts=oof_delta.tolist(),
            source_heldout_quality_within_original_1pp=bool((100*oof_delta/n>=-1).all()),
            full_calibration_net_gpu_forecast_percent=100*(saved-sum(cheapcost))/cost.sum(),
            source_heldout_net_gpu_forecast_percent=100*(oof_saved-sum(cheapcost))/cost.sum(),
            full_calibration_primary_counts={'reference':after.sum(0).tolist(),'adaptive':adaptive.sum(0).tolist(),**{k:v.sum(0).tolist() for k,v in controls.items()}},
            cheap_controls_that_may_dominate=potential_controls,folds=folds,
            serving_head=dict(head,margin=margin,calibration_rule='Maximize skipped full-program GPU forecast under the original aggregate1pp per-metric tolerance; source-heldout screening required.'))
        print(json.dumps(dict(family=family,exits=exits,oof_exits=oof_exits,oof_delta=oof_delta.tolist(),oof_net_gpu_forecast=models[family]['source_heldout_net_gpu_forecast_percent'],possible_control_dominance=potential_controls)),flush=True)
    ready=all(v['source_heldout_quality_within_original_1pp'] and v['source_heldout_net_gpu_forecast_percent']>=5 and not v['cheap_controls_that_may_dominate'] for v in models.values())
    atomic(HERE/'RESULTS.json',dict(models=models,weights_updated=False,new_teacher_calls=0,new_generations=0,
        fresh_confirmation_used=False,all_model_screen_promising=ready,success_demonstrated=False,
        cost_is_separate_run_forecast_only=True,requires_actual_execution_and_blinded_paired_check=True,
        scope='Development-only source-group threshold cross-validation. Same1pp tolerance; no independent-test or population-risk claim.'))
    if ready:
        for family,v in models.items():atomic(HERE/'calibrated'/family/'selected.json',v['serving_head'])

if __name__=='__main__':main()
