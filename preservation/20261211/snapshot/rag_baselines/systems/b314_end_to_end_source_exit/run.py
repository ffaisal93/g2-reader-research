"""Calibrate the deployed cascade, not an all-four-candidate subcomponent.

Three predeclared estimators: direct jointly trained source head, adapted
within-question ranker, frozen-base within-question ranker. One source-adequacy
exit threshold. No source-format or family label enters the online decision.
CAL-only constraints: Avg3 >= best fixed actor globally AND in each of three
training strata; generated tokens <= always planning. Choose macro-stratum
Avg3, then lower token cost. CHECK is already inspected development evidence.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
from systems.b304_bounded_portfolio.data import observations as old_observations,ARMS
HERE=ROOT/'experiments/b314_end_to_end_source_exit'

def initial(scores,adequacy,answers,threshold):
 # These arguments contain exactly the two observed answers, no R or F.
 assert len(scores)==len(adequacy)==len(answers)==2
 incumbent=(1 if not answers[0].strip() else int(scores[1]>scores[0])) if answers[1].strip() else 0
 if answers[1]==answers[0]:incumbent=0
 return incumbent,bool(adequacy[incumbent]<threshold)

def main(a):
 role=Path(a.role_root).resolve();rank=Path(a.rank_root).resolve();absolute=Path(a.absolute_root).resolve();features=Path(a.feature_root).resolve();result={};meta={}
 for f in ['q3','q35','gemma4_e4b']:
  meta[f]={r['id']:r for r in read(ROOT/'experiments/b297_expert_readout_repair/inputs'/(f+'.jsonl'))+read(ROOT/'experiments/b298_expanded_source_calibration/inputs'/(f+'.jsonl'))}
  rows=old_observations(f);cal=np.array([r['subset']!='check' for r in rows]);y=np.array([r['quality'] for r in rows]);groups=np.array(['chart' if meta[f][r['id']]['curriculum']=='human_chart_train' else 'native_'+meta[f][r['id']]['stratum'] for r in rows]);assert set(groups)=={'chart','native_prose','native_figure_or_table'}
  if features!=ROOT/'experiments/b297_expert_readout_repair':
   for r in rows:
    p=features/'features'/f/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json');v=json.loads(p.read_text());fp=p.with_suffix('.npz');assert v['feature_file_sha256']==hashlib.sha256(fp.read_bytes()).hexdigest();z=np.load(fp);assert [v['unique_answers'][v['arm_indices'][arm]] for arm in ARMS]==r['answers'];r['source_features']={k:np.array([z[k][v['arm_indices'][arm]] for arm in ARMS]) for k in ['adapted','frozen']}
  work=np.array([[r['work'][arm] for arm in ARMS] for r in rows]);search=np.array([r['work']['search'] for r in rows]);reference=work[:,0]+search+work[:,2];profiles=[];states={};n=len(rows);idx=np.arange(n)
  for method in ['trained_absolute','adapted_pair','frozen_pair']:
   feature='frozen' if method=='frozen_pair' else 'adapted';h=np.array([r['source_features'][feature] for r in rows]);path=role/'training'/f/'quality_head.pt' if method=='trained_absolute' else absolute/'training'/f/(feature+'_source_head.pt');head=torch.load(path,weights_only=True);p=torch.sigmoid(torch.nn.functional.linear(torch.tensor(h,dtype=head['weight'].dtype),head['weight'],head['bias'])).numpy();adequacy=p.min(2)
   if method=='trained_absolute':score=p.mean(2)
   else:
    pair=torch.load(rank/'training'/f/(feature+'_head.pt'),weights_only=True);score=(h@pair['weight'].numpy().T).mean(2)
   thresholds=sorted(set([0.,1.000001]+[float(np.nextafter(float(v),np.inf)) for v in adequacy[cal,:2].ravel()]));masks=[cal]+[cal&(groups==g) for g in sorted(set(groups))]
   for threshold in thresholds:
    route=[];expanded=[];source_queries=[]
    for i,r in enumerate(rows):
     incumbent,expand=initial(score[i,:2],adequacy[i,:2],r['answers'][:2],threshold);known=[0,1];chosen=incumbent
     if expand:
      known.append(2);available=[k for k in known if r['answers'][k].strip()];chosen=max(available,key=lambda k:(score[i,k],-k)) if available else 0
     route.append(chosen);expanded.append(expand);source_queries.append(len({r['answers'][k] for k in known if r['answers'][k].strip()}))
    route=np.array(route);expanded=np.array(expanded);spent=work[:,0]+search+work[:,1]+expanded*work[:,2];value=y[idx,route];margins=[];group_scores=[]
    for mask in masks:
     actual=float(value[mask].mean());best=float(y[mask].mean(0).mean(1).max());margins.append(actual-best);group_scores.append(actual)
    budget=bool(spent[cal].sum()<=reference[cal].sum());count=value[cal].sum(0).tolist();qualified=bool(min(margins)>=-1e-12 and budget);key=method+'/'+str(threshold);profile=dict(key=key,method=method,threshold=threshold,counts=count,global_avg3_floor=margins[0]>=-1e-12,all_training_strata_avg3_floor=min(margins[1:])>=-1e-12,worst_stratum_margin=min(margins[1:]),macro_training_stratum_avg3=float(np.mean(group_scores[1:])),token_budget=budget,qualifies=qualified,generated_tokens=int(spent[cal].sum()),expanded=int(expanded[cal].sum()));profiles.append(profile);states[key]=(route,value,expanded,spent,np.array(source_queries))
  eligible=[v for v in profiles if v['qualifies']];chosen=max(eligible,key=lambda v:(v['macro_training_stratum_avg3'],-v['generated_tokens'],v['key'])) if eligible else None;summary={}
  if chosen:
   route,value,expanded,spent,queries=states[chosen['key']]
   for label,mask in [('calibration',cal),('development_check',~cal)]+[('check_'+g,(~cal)&(groups==g)) for g in sorted(set(groups))]:
    count=value[mask].sum(0);controls={arm:y[mask,k].sum(0).tolist() for k,arm in enumerate(ARMS)};summary[label]=dict(n=int(mask.sum()),counts=count.tolist(),controls=controls,avg3_floor=bool(count.sum()>=max(sum(v) for v in controls.values())),generated_tokens=int(spent[mask].sum()),reference_generated_tokens=int(reference[mask].sum()),expansions=int(expanded[mask].sum()),routes=np.bincount(route[mask],minlength=4).tolist(),generation_calls=int(3*mask.sum()+3*expanded[mask].sum()),cached_source_passes=int(queries[mask].sum()))
  result[f]=dict(chosen=chosen,summary=summary,profiles=profiles)
 atomic(HERE/a.tag/'RESULTS.json',dict(models=result,macro_stratum_selection_not_online_taxonomy=True,no_held_source_weight_fitting=True,no_cost_or_success_claim=True,previously_inspected_check_is_development=True,source_query_cost_not_in_token_proxy=True));print(json.dumps({f:dict(chosen=d['chosen'],summary=d['summary']) for f,d in result.items()}),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--role-root',required=True);p.add_argument('--rank-root',required=True);p.add_argument('--absolute-root',required=True);p.add_argument('--feature-root',required=True);p.add_argument('--tag',required=True);main(p.parse_args())
