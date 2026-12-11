"""Matched candidate-quality diagnostic; every compared proposal is observed.

All-candidate selection spends every expert: it is an upper-cost diagnostic,
never an adaptive serving-cost claim. Select the readout variant on SELECT;
report CHECK without refitting and retain each metric/domain separately.
"""
import hashlib,json
import numpy as np
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b297_expert_readout_repair.features import HERE,CRITIC,FUSION,CONTROL
from systems.b293_late_source_comparison.run import ACTORS
ARMS=['joint','text','refined','fusion'];METRICS=['correct','factually_correct','complete']

def main(family):
    split=json.loads((CRITIC/'CALIBRATION_SPLIT.json').read_text());am=json.loads((ACTORS/'teacher/MAP.json').read_text());rm=json.loads((CONTROL/'MAP.json').read_text());fm=json.loads((FUSION/'teacher/MAP.json').read_text());rows=[r for r in read(HERE/'inputs'/(family+'.jsonl')) if r['split']=='validation'];ids=[r['id'] for r in rows];sel=np.array([qid in split['selection_ids'] for qid in ids]);y=[]
    def grade(folder,uid):
        v=json.loads((folder/(uid+'.json')).read_text())['judge'];return [int(v[k]) for k in METRICS]
    for row in rows:
        q=row['id'];y.append([grade(ACTORS/'teacher/primary',am[family+'::'+a+'::'+q]) for a in ['joint','text']]+[grade(ACTORS/'teacher/primary',rm[family+'::'+q]),grade(FUSION/'teacher/primary',fm[family+'::'+q])])
    y=np.array(y);available=np.array([[bool(r['answers'][a].strip()) for a in ARMS] for r in rows]);assert available.any(1).all(), 'All-empty cases need an explicit failure route, not a scored answer.'
    complete=HERE/'training'/family/'COMPLETE.json';variants=json.loads(complete.read_text())['variants'] if complete.exists() else [];pdict={}
    for name in variants:
        pr={r['id']:r for r in read(HERE/'predictions'/family/(name+'.jsonl'))};pdict[name]=np.array([[pr[q]['probabilities'][a] for a in ARMS] for q in ids])
    # Old-head control includes newly observed fusion features, not old future
    # answer guesses or model-origin heuristics.
    old=[]
    for q in ids:
        m=json.loads((HERE/'features'/family/(hashlib.sha256(q.encode()).hexdigest()+'.json')).read_text());old.append([m['old_probabilities'][m['arm_indices'][a]] for a in ARMS])
    pdict['unchanged_head']=np.array(old);profiles={};states={}
    for name,p in pdict.items():
        for reduction in ['minimum','mean']:
            # Equal mean is the expected Avg3 objective. Minimum is the
            # previous conservative bottleneck control; neither invents a
            # manually weighted strict/factual/completeness utility.
            utility=p.min(2) if reduction=='minimum' else p.mean(2)
            utility=np.where(available,utility,-np.inf)
            route=np.argmin(-utility,axis=1);v=y[np.arange(len(y)),route];key=name+'/'+reduction;states[key]=(route,v);profiles[key]=dict(selection_counts=v[sel].sum(0).tolist(),check_counts=v[~sel].sum(0).tolist(),check_routes=np.bincount(route[~sel],minlength=4).tolist())
    # The unchanged-primary-label fit is an ablation, not a repaired-source
    # controller candidate: known source/primary contradictions are retained
    # in that control deliberately. Decide this before fitting or CHECK use.
    eligible=[k for k in profiles if k.split('/')[0] in variants and k.split('/')[0].endswith('_source')] or list(profiles)
    chosen=max(eligible,key=lambda k:(sum(profiles[k]['selection_counts']),profiles[k]['selection_counts'][0],k));route,v=states[chosen];subsets={}
    for name,mask in [('selection',sel),('check',~sel),('check_native',~sel & np.array([r['curriculum']!='human_chart_train' for r in rows])),('check_chart',~sel & np.array([r['curriculum']=='human_chart_train' for r in rows]))]:
        if not mask.any():continue
        controls={a:y[mask,i].sum(0).tolist() for i,a in enumerate(ARMS)};count=v[mask].sum(0).tolist();subsets[name]=dict(n=int(mask.sum()),selected=count,controls=controls,meets_each_fixed_metric=bool(np.all(np.array(count)>=np.max(np.array(list(controls.values())),axis=0))))
    atomic(HERE/'diagnosis'/(family+'.json'),dict(chosen_on_selection=chosen,profiles=profiles,subsets=subsets,all_candidates_actually_generated_and_charged_before_selection=True,no_cost_saving_claim=True,not_independent_confirmation=True,no_main_benchmark_table_change=True));write(HERE/'diagnosis'/(family+'_decisions.jsonl'),[dict(id=q,subset='selection' if sel[i] else 'check',route=ARMS[int(route[i])],quality=v[i].tolist(),analysis_only=True) for i,q in enumerate(ids)]);print(json.dumps(dict(family=family,chosen=chosen,subsets=subsets)))

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);main(p.parse_args().family)
