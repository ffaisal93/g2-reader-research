"""One learned alternative, source-grounded incumbent preservation, CAL only.

act() receives only predicted training-learned gains, FIT costs and lambda.
It cannot see any future proposal, source-verdict score, or quality label.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from systems.b156_native_source_clean_policy.native import ROOT,atomic
from systems.b304_bounded_portfolio.data import observations,fit_work,ARMS
HERE=ROOT/'experiments/b304_bounded_portfolio'
def act(gain,cost,penalty):
 value=np.concatenate([np.zeros((len(gain),1)),np.clip(gain,-1,1)-penalty*cost],axis=1);return np.argmax(value,axis=1)
def breakpoints(gain,cost):
 g=np.concatenate([np.zeros((len(gain),1)),np.clip(gain,-1,1)],1);c=np.r_[0.,cost];points={0.}
 for a in range(len(c)):
  for b in range(a):
   if c[a]==c[b]:continue
   points.update(float(v) for v in (g[:,a]-g[:,b])/(c[a]-c[b]) if np.isfinite(v) and v>0)
 points=sorted(points);return [0.]+[(a+b)/2 for a,b in zip(points,points[1:])]+[max(points[-1]+1,1/min(cost)+1)]
def main(a):
 headroot=Path(a.head_root);forecastroot=Path(a.forecast_root);configroot=Path(a.config_root);results={}
 for family in ['q3','q35','gemma4_e4b']:
  rows=observations(family);cal=np.array([r['subset']!='check' for r in rows]);check=~cal;native=np.array([r['native'] for r in rows]);y=np.array([r['quality'] for r in rows]);config=(dict(readout=json.loads((headroot/'RESULTS.json').read_text())['models'][family]['chosen'],reduction='mean') if getattr(a,'pairwise',False) else json.loads((configroot/'deployment'/(family+'.json')).read_text()));name=config['readout'];reduction=config['reduction'];feature='frozen' if name in ['frozen_source','frozen'] else 'adapted';head=torch.load(headroot/'training'/family/(name+'_head.pt'),map_location='cpu',weights_only=True);forecastname=('generation_' if a.state=='generation' else feature+'_')+getattr(a,'gain_target','source');gainhead=torch.load(forecastroot/'training'/family/(forecastname+'.pt'),map_location='cpu',weights_only=True)
  # Actual source verdicts are used only AFTER act chooses one alternative.
  h=np.array([r['source_features'][feature] for r in rows]);logits=torch.nn.functional.linear(torch.tensor(h,dtype=head['weight'].dtype),head['weight'],head['bias']);p=(logits if getattr(a,'pairwise',False) else torch.sigmoid(logits)).numpy();u=p.min(2) if reduction=='minimum' else p.mean(2);x=np.array([r['generation_state'] if a.state=='generation' else r['source_features'][feature][0] for r in rows]);gain=torch.nn.functional.linear(torch.tensor(x,dtype=gainhead['weight'].dtype),gainhead['weight'],gainhead['bias']).numpy();cost=fit_work(family);profiles=[];states={};work=np.array([[r['work'][k] for k in ARMS] for r in rows]);search=np.array([r['work']['search'] for r in rows]);reference=work[:,0]+search+work[:,2];fixed=[work[:,0],work[:,1],reference,work[:,3]];target=np.max(y[cal].sum(0),axis=0)
  for penalty in breakpoints(gain[cal],cost):
   action=act(gain,cost,penalty);route=np.zeros(len(rows),dtype=int);queries=np.full(len(rows),int(a.state!='generation'));calls=np.full(len(rows),2,dtype=int);spent=work[:,0]+search
   for i,k in enumerate(action):
    if not k:continue
    spent[i]+=work[i,k];calls[i]+=1 if k==1 else 3;queries[i]=max(queries[i],1)
    # An observed empty or identical proposal cannot improve J and receives no
    # extra query. No unobserved answer participates in act's decision.
    if rows[i]['answers'][k].strip() and rows[i]['answers'][k]!=rows[i]['answers'][0]:
     queries[i]+=1
     if u[i,k]>u[i,0]:route[i]=k
   value=y[np.arange(len(rows)),route];count=value[cal].sum(0);feasible=bool(np.all(count>=target));token_budget=bool(spent[cal].sum()<=reference[cal].sum());dominated=any(np.all(y[cal,k].sum(0)>=count) and fixed[k][cal].sum()<=spent[cal].sum() and (np.any(y[cal,k].sum(0)>count) or fixed[k][cal].sum()<spent[cal].sum()) for k in range(4));key=str(penalty);profiles.append(dict(key=key,lambda_token_proxy=penalty,counts=count.tolist(),quality_floor=feasible,token_budget=token_budget,dominated_by_fixed=bool(dominated),generated_tokens=int(spent[cal].sum()),reference_generated_tokens=int(reference[cal].sum()),actions=np.bincount(action[cal],minlength=4).tolist(),generation_calls=int(calls[cal].sum()),cached_source_passes=int(queries[cal].sum())));states[key]=(route,value,action,spent,calls,queries)
  eligible=[v for v in profiles if v['quality_floor'] and v['token_budget'] and not v['dominated_by_fixed']];chosen=max(eligible,key=lambda v:(sum(v['counts']),-v['generated_tokens'],-v['generation_calls'])) if eligible else None;summary=None
  if chosen:
   route,value,action,spent,calls,queries=states[chosen['key']];summary={}
   for label,mask in [('calibration',cal),('check',check),('check_native',check&native),('check_chart',check&~native)]:
    controls={arm:y[mask,k].sum(0).tolist() for k,arm in enumerate(ARMS)};count=value[mask].sum(0);summary[label]=dict(n=int(mask.sum()),counts=count.tolist(),controls=controls,quality_floor=bool(np.all(count>=np.max(np.array(list(controls.values())),axis=0))),actions=np.bincount(action[mask],minlength=4).tolist(),returned=np.bincount(route[mask],minlength=4).tolist(),generated_tokens=int(spent[mask].sum()),reference_generated_tokens=int(reference[mask].sum()),generation_calls=int(calls[mask].sum()),cached_source_passes=int(queries[mask].sum()))
  results[family]=dict(chosen=chosen,summary=summary,head=name,reduction=reduction,fit_mean_incremental_tokens=cost.tolist(),profiles=len(profiles),actual_serving_not_measured=True);atomic(HERE/a.tag/(family+'_PROFILES.json'),profiles)
 atomic(HERE/a.tag/'RESULTS.json',dict(models=results,state=a.state,within_question_ranker=getattr(a,'pairwise',False),gain_target=getattr(a,'gain_target','source'),all_gains_fit_on234_questions_only=True,selection_on134_clean_train_dev_questions_only=True,old_check_is_development_not_independent_confirmation=True,one_alternative_only=True,no_online_teacher=True,token_proxy_is_not_actual_compute_or_latency=True,no_success_claim=True));print(json.dumps(results))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--head-root',required=True);p.add_argument('--forecast-root',required=True);p.add_argument('--config-root',required=True);p.add_argument('--state',choices=['generation','source'],default='generation');p.add_argument('--pairwise',action='store_true');p.add_argument('--gain-target',choices=['source','primary','source_option','primary_option'],default='source');p.add_argument('--tag',required=True);main(p.parse_args())
