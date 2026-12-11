"""Screen the fixed adequacy scores against the unchanged full reference.

Internal TRAIN-validation calibration; not fresh evaluation or actual serving.
"""
import json
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b288_full_reference_controls.run import HERE,ACTORS
PILOT=HERE.parent/'b287_adequacy_cascade'

def main():
    rows=read(HERE/'INPUTS.jsonl');mapping=json.loads((HERE/'MAP.json').read_text());am=json.loads((ACTORS/'teacher/MAP.json').read_text());result={}
    def quality(uid):
        g=json.loads((ACTORS/'teacher/primary'/(uid+'.json')).read_text())['judge'];return [int(g[k]) for k in ['correct','factually_correct','complete']]
    for family in ['q3','q35','gemma4_e4b']:
        scores={r['id']:r for r in read(PILOT/family/'SCORES.jsonl')};j=[];t=[];ref=[];tcost=[];rcost=[];prior=[];answer=[];nonempty=[]
        for r in rows:
            stem=__import__('hashlib').sha256(r['id'].encode()).hexdigest()+'.json';a=json.loads((ACTORS/'records'/family/stem).read_text());v=json.loads((HERE/'records'/family/stem).read_text());assert v['complete'];j.append(quality(am[family+'::joint::'+r['id']]));t.append(quality(am[family+'::text::'+r['id']]));ref.append(quality(mapping[family+'::'+r['id']]));tcost.append(a['arms']['text']['generation_gpu_seconds']+a['arms']['text'].get('feature_gpu_seconds',0.));rcost.append(v['joint_generation']['generation_gpu_seconds']+sum(v['stages'][k]['generation_gpu_seconds'] for k in ['search','locate','ground','solve']));prior.append(scores[r['id']]['input_adequacy']);answer.append(scores[r['id']]['answer_adequacy']);nonempty.append(bool(a['arms']['text']['answer'].strip()))
        j=np.asarray(j);t=np.asarray(t);ref=np.asarray(ref);tcost=np.asarray(tcost);rcost=np.asarray(rcost);prior=np.asarray(prior);answer=np.asarray(answer);nonempty=np.asarray(nonempty);profiles=[];a_rows=[];b_rows=[]
        for pre in [0,.25,.5,.75,1]:
            for post in [0,.25,.5,.75,1,float('inf')]:
                attempted=(prior>pre) if post<1 else np.zeros(len(rows),bool);exits=attempted&(answer>post)&nonempty;policy=np.where(exits[:,None],t,ref);cost=attempted*tcost+(~exits)*rcost;feasible=True;domains={}
                for domain in ['native_fit','human_chart_train']:
                    mask=np.asarray([r['curriculum']==domain for r in rows]);target=np.maximum.reduce([j[mask].sum(0),t[mask].sum(0),ref[mask].sum(0)]);count=policy[mask].sum(0);feasible=feasible and bool(np.all(count>=target));domains[domain]=dict(policy_counts=count.tolist(),target_counts=target.tolist(),joint_counts=j[mask].sum(0).tolist(),text_counts=t[mask].sum(0).tolist(),full_counts=ref[mask].sum(0).tolist())
                profiles.append(dict(pre_threshold=pre,answer_threshold=post,feasible=feasible,text_attempts=int(attempted.sum()),text_exits=int(exits.sum()),forecast_gpu_seconds=float(cost.sum()),domains=domains))
        for domain in ['native_fit','human_chart_train']:
            mask=np.asarray([r['curriculum']==domain for r in rows]);target=np.maximum.reduce([j[mask].sum(0),t[mask].sum(0),ref[mask].sum(0)])
            for k in range(3):a_rows.append((mask*(t[:,k]-ref[:,k])).astype(float));b_rows.append(float(target[k]-ref[mask,k].sum()))
        oracle=milp(c=tcost-rcost,integrality=np.ones(len(rows)),bounds=Bounds(np.zeros(len(rows)),np.ones(len(rows))),constraints=LinearConstraint(np.asarray(a_rows),np.asarray(b_rows),np.full(6,np.inf)),options=dict(time_limit=10))
        feasible=[p for p in profiles if p['feasible']];chosen=min(feasible,key=lambda p:(p['forecast_gpu_seconds'],p['text_attempts'],-p['pre_threshold'],-p['answer_threshold'])) if feasible else None;result[family]=dict(n=len(rows),counts={k:v.sum(0).tolist() for k,v in dict(joint=j,text=t,full_reference=ref).items()},chosen=chosen,feasible_profiles=len(feasible),oracle_copy_portfolio_feasible=bool(oracle.success),oracle_status=str(oracle.message),forecast_full_gpu_seconds=float(rcost.sum()),nontrivial_forecast_promising=bool(chosen and 0<chosen['text_exits']<len(rows) and chosen['forecast_gpu_seconds']<rcost.sum()))
        atomic(HERE/(family+'_PROFILES.json'),profiles)
    atomic(HERE/'ADEQUACY_SCREEN.json',dict(models=result,all_models_forecast_promising=all(v['nontrivial_forecast_promising'] for v in result.values()),threshold_calibration_only_on_internal_training_validation=True,quality_oracle_uses_labels_for_diagnosis_only_not_online_routing=True,actual_parallel_serving_not_measured=True,not_a_fresh_or_benchmark_success=True));print(json.dumps(result))

if __name__=='__main__':main()
