"""Observed-source-adequacy exit: no prediction of an unseen expert answer.

J and T are produced with SEARCH. Compare their source-grounded scores.
Only if the selected observed answer has low absolute source adequacy, execute R and compare observed J/T/R.
One threshold from clean134 CAL; existing CHECK is diagnosis, never selection.
Primary criterion Avg3 as in project tables; all three counts reported separately.
Generated token budget is a proxy, never a compute or latency claim.
"""
import json
import numpy as np
import torch
from systems.b156_native_source_clean_policy.native import ROOT,atomic
from systems.b304_bounded_portfolio.data import observations,ARMS
HERE=ROOT/'experiments/b307_observed_adequacy_exit';HEADS=ROOT/'experiments/b305_within_question_ranker';ABSOLUTE=ROOT/'experiments/b302_consistent_source_repair'
def main():
 configs=json.loads((HEADS/'RESULTS.json').read_text())['models'];result={}
 for f in ['q3','q35','gemma4_e4b']:
  rows=observations(f);cal=np.array([r['subset']!='check' for r in rows]);y=np.array([r['quality'] for r in rows]);feature=configs[f]['chosen'];head=torch.load(HEADS/'training'/f/(feature+'_head.pt'),weights_only=True);h=np.array([r['source_features'][feature] for r in rows]);u=(h@head['weight'].numpy().T).mean(2);n=len(rows);ids=np.arange(n);base_route=np.argmax(u[:,:2],1);absolute=torch.load(ABSOLUTE/'training'/f/(feature+'_source_head.pt'),weights_only=True);adequacy=torch.sigmoid(torch.nn.functional.linear(torch.tensor(h,dtype=absolute['weight'].dtype),absolute['weight'],absolute['bias'])).numpy().min(2);gap=adequacy[ids,base_route]
  for i,r in enumerate(rows):
   if not r['answers'][1].strip() or r['answers'][1]==r['answers'][0]:base_route[i]=0;gap[i]=adequacy[i,0]
  for i,r in enumerate(rows):
   for k in range(3):
    if not r['answers'][k].strip():u[i,k]=-np.inf
  later_route=np.argmax(u[:,:3],1);thresholds=sorted(set([0.,float(max(gap[cal])+1)]+[float(np.nextafter(x,np.inf)) for x in gap[cal]]));w=np.array([[r['work'][k] for k in ARMS] for r in rows]);search=np.array([r['work']['search'] for r in rows]);reference=w[:,0]+search+w[:,2];profiles=[];states={};fixed_counts=y[cal].sum(0);avg_target=max(fixed_counts.sum(1))
  for threshold in thresholds:
   expand=gap<threshold;route=np.where(expand,later_route,base_route);value=y[ids,route];spent=w[:,0]+search+w[:,1]+expand*w[:,2];count=value[cal].sum(0);budget=bool(spent[cal].sum()<=reference[cal].sum());qualified=bool(count.sum()>=avg_target and budget);record=dict(threshold=threshold,counts=count.tolist(),avg3_floor=bool(count.sum()>=avg_target),every_metric_floor=bool(np.all(count>=fixed_counts.max(0))),token_budget=budget,qualifies=qualified,expansions=int(expand[cal].sum()),generated_tokens=int(spent[cal].sum()));profiles.append(record);states[threshold]=(route,value,expand,spent)
  qualified=[v for v in profiles if v['qualifies']];chosen=max(qualified,key=lambda v:(sum(v['counts']),-v['generated_tokens'])) if qualified else None;summary={}
  if chosen:
   route,value,expand,spent=states[chosen['threshold']]
   for name,mask in [('calibration',cal),('development_check',~cal)]:
    controls={a:y[mask,k].sum(0).tolist() for k,a in enumerate(ARMS)};count=value[mask].sum(0);summary[name]=dict(n=int(mask.sum()),counts=count.tolist(),controls=controls,avg3_floor=bool(count.sum()>=max(sum(v) for v in controls.values())),every_metric_floor=bool(np.all(count>=np.max(np.array(list(controls.values())),0))),expansions=int(expand[mask].sum()),routes=np.bincount(route[mask],minlength=4).tolist(),generated_tokens=int(spent[mask].sum()),reference_generated_tokens=int(reference[mask].sum()),generation_calls=int(3*mask.sum()+3*expand[mask].sum()),cached_source_passes=int(2*mask.sum()+sum(bool(expand[i] and rows[i]['answers'][2].strip() and rows[i]['answers'][2] not in rows[i]['answers'][:2]) for i in np.where(mask)[0])))
  result[f]=dict(chosen=chosen,summary=summary,profiles=profiles,selected_feature=feature)
 atomic(HERE/'RESULTS.json',dict(models=result,quality_selection='Avg3 >= best fixed Avg3; three component counts disclosed; unlike earlier stronger synthetic metricwise floor.',exit_signal='Minimum of three source-adequacy probabilities of the selected J/T answer; same hidden feature representation, no extra source pass.',no_future_answer_used_for_exit=True,no_cost_claim=True,previously_inspected_check_not_confirmation=True));print(json.dumps({f:dict(chosen=d['chosen'],summary=d['summary']) for f,d in result.items()}),flush=True)
if __name__=='__main__':main()
