"""Training-validation replay of an actual-source early-answer cascade.

Select on64, freeze, inspect disjoint64. No future answer enters an earlier
decision. Stage timing sums are forecasts, not actual conditional serving.
"""
import argparse,hashlib,json
import numpy as np
from systems.b292_trained_source_critic.data import HERE,FAMILIES,ACTORS
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
CONTROLS=ROOT/'experiments/b288_full_reference_controls'

def main(families=None):
    split=json.loads((HERE/'CALIBRATION_SPLIT.json').read_text());rows=[r for r in read(HERE/'data/q3.jsonl') if r['split']=='validation'];selection=np.asarray([r['id'] in split['selection_ids'] for r in rows]);check=~selection;am=json.loads((ACTORS/'teacher/MAP.json').read_text());rm=json.loads((CONTROLS/'MAP.json').read_text());result={}
    def quality(uid):
        g=json.loads((ACTORS/'teacher/primary'/(uid+'.json')).read_text())['judge'];return [int(g[k]) for k in ['correct','factually_correct','complete']]
    if (HERE/'POLICY_RESULTS.json').exists():result.update(json.loads((HERE/'POLICY_RESULTS.json').read_text())['models'])
    for family in families or FAMILIES:
        j=[];t=[];ref=[];jc=[];tc=[];sc=[];tail=[];copy=[];qj=[];qt=[];pj=[];pt=[];same=[]
        for r in rows:
            stem=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';e=json.loads((HERE/'evaluation'/family/stem).read_text());a=json.loads((ACTORS/'records'/family/stem).read_text());v=json.loads((CONTROLS/'records'/family/stem).read_text());j.append(quality(am[family+'::joint::'+r['id']]));t.append(quality(am[family+'::text::'+r['id']]));ref.append(quality(rm[family+'::'+r['id']]));jc.append(a['arms']['joint']['generation_gpu_seconds']);tc.append(a['arms']['text']['generation_gpu_seconds']);sc.append(v['stages']['search']['generation_gpu_seconds']);tail.append(sum(v['stages'][k]['generation_gpu_seconds'] for k in ['locate','ground','solve']));copy.append(e['source_snapshot_gpu_seconds']);qj.append(e['scores']['joint']['gpu_seconds']);qt.append(0. if 'text' in e['exact_duplicate_score_reuse'] else e['scores']['text']['gpu_seconds']);pj.append(e['scores']['joint']['minimum_quality']);pt.append(e['scores']['text']['minimum_quality']);same.append(a['arms']['joint']['answer']==a['arms']['text']['answer'])
        j,t,ref,jc,tc,sc,tail,copy,qj,qt,pj,pt,same=map(np.asarray,[j,t,ref,jc,tc,sc,tail,copy,qj,qt,pj,pt,same]);baseline=jc+sc+tail;profiles=[];details={}
        for tj in [0,.5,.75,.9,.95,1]:
            for use_text in [False,True]:
                for tt in [0,.5,.75,.9,.95,1]:
                    key=str(tj)+'/'+str(int(use_text))+'/'+str(tt)
                    if tj==0:route=np.zeros(len(rows),dtype=int);cost=jc.copy();kind='compiled_joint'
                    elif tj>=1 and (not use_text or tt>=1):route=np.full(len(rows),2,dtype=int);cost=baseline.copy();kind='compiled_reference'
                    elif tj>=1 and use_text and tt==0:route=np.ones(len(rows),dtype=int);cost=tc.copy();kind='compiled_text'
                    else:
                        stopj=(pj>tj) if tj<1 else np.zeros(len(rows),dtype=bool);attempt=(~stopj)&use_text&(tt<1);stopt=attempt&((pt>tt) if tt>0 else np.ones(len(rows),dtype=bool));route=np.where(stopj,0,np.where(stopt,1,2));cost=jc+sc+copy+(qj if tj<1 else 0.)+attempt*tc+attempt*(qt if tt>0 else 0.)+(route==2)*tail;kind='adaptive'
                    value=np.stack([j,t,ref])[route,np.arange(len(rows))];counts=value[selection].sum(0);target=np.maximum.reduce([j[selection].sum(0),t[selection].sum(0),ref[selection].sum(0)]);feasible=bool(np.all(counts>=target));forecast=float(cost[selection].sum());dominated=any(np.all(control[selection].sum(0)>=counts) and float(cc[selection].sum())<=forecast and (np.any(control[selection].sum(0)>counts) or float(cc[selection].sum())<forecast) for control,cc in [(j,jc),(t,tc),(ref,baseline)])
                    profiles.append(dict(key=key,joint_threshold=tj,try_text=use_text,text_threshold=tt,kind=kind,selection_counts=counts.tolist(),selection_feasible=feasible,selection_forecast_gpu_seconds=forecast,selection_quality_dominated_by_cheaper_fixed_actor=bool(dominated),selection_routes=np.bincount(route[selection],minlength=3).tolist()));details[key]=(route,value,cost)
        options=[p for p in profiles if p['selection_feasible'] and not p['selection_quality_dominated_by_cheaper_fixed_actor'] and p['selection_forecast_gpu_seconds']<=float(baseline[selection].sum())];chosen=max(options,key=lambda p:(sum(p['selection_counts']),-p['selection_forecast_gpu_seconds'],p['kind']!='adaptive')) if options else None;report=None
        if chosen:
            route,value,cost=details[chosen['key']];count=value[check].sum(0);target=np.maximum.reduce([j[check].sum(0),t[check].sum(0),ref[check].sum(0)]);report=dict(n=int(check.sum()),counts=count.tolist(),percent=(100*value[check].mean(0)).tolist(),joint_counts=j[check].sum(0).tolist(),text_counts=t[check].sum(0).tolist(),full_counts=ref[check].sum(0).tolist(),routes=np.bincount(route[check],minlength=3).tolist(),global_quality_floor=bool(np.all(count>=target)),forecast_gpu_seconds=float(cost[check].sum()),forecast_reference_gpu_seconds=float(baseline[check].sum()),by_domain={d:dict(n=int((check&np.asarray([r['curriculum']==d for r in rows])).sum()),counts=value[check&np.asarray([r['curriculum']==d for r in rows])].sum(0).tolist()) for d in ['native_fit','human_chart_train']},not_actual_warm_cost=True)
            atomic(HERE/'frozen'/(family+'.json'),{k:chosen[k] for k in ['joint_threshold','try_text','text_threshold','kind']})
        atomic(HERE/(family+'_PROFILES.json'),profiles);result[family]=dict(selection_choice=chosen,held_source_development_check=report,preliminary_quality_cost_eligible=bool(chosen and chosen['kind']=='adaptive' and report['global_quality_floor'] and report['forecast_gpu_seconds']<report['forecast_reference_gpu_seconds']),online_teacher=False)
    atomic(HERE/'POLICY_RESULTS.json',dict(models=result,common_eligible_for_source_audit_and_actual_serving=len(result)==len(FAMILIES) and all(v['preliminary_quality_cost_eligible'] for v in result.values()),selection_and_check_sources_disjoint=True,source_reference_labels_not_edited=True,no_actual_or_fresh_quality_cost_success_claim=True));print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--family',action='append',choices=FAMILIES);main(p.parse_args().family)
