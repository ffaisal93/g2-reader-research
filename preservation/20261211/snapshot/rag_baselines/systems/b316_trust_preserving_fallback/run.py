"""The controller decides whether to plan; the existing preserving solver decides
its final answer. Do not second-guess a completed R with a cheap classifier.
No new weights: same B315 heads, same54 source-disjoint calibration questions.
Constant always-stop / always-plan paths remove provably unused work.
"""
import argparse,json
import numpy as np
import torch
from systems.b156_native_source_clean_policy.native import ROOT,atomic
from systems.b311_all_expert_role_readouts.run import observations
from systems.b314_end_to_end_source_exit.run import initial
HERE=ROOT/'experiments/b316_trust_preserving_fallback';HEADS=ROOT/'experiments/b315_honest_score_correction';ARMS=['joint','text','refined','fusion']
def main(family):
 rows=observations(family);split=json.loads((HEADS/'SPLIT.json').read_text());cal=np.array([r['id'] in split['threshold_calibration_ids'] for r in rows]);check=np.array([r['subset']=='check' for r in rows]);assert (int(cal.sum()),int(check.sum()))==(54,64);y=np.array([r['quality'] for r in rows]);h=np.array([r['source_features']['adapted'] for r in rows]);work=np.array([[r['work'][a] for a in ARMS] for r in rows]);search=np.array([r['work']['search'] for r in rows]);reference=work[:,0]+search+work[:,2];fixedcost=[work[:,0],work[:,1],reference,work[:,3]];target=max(y[cal].sum(0).sum(1));result={}
 for condition in ['identity','own_fit_control','honest']:
  p=HEADS/'training'/family/(condition+'_head.pt');head=torch.load(p,weights_only=True);prob=torch.sigmoid(torch.nn.functional.linear(torch.tensor(h,dtype=head['weight'].dtype),head['weight'],head['bias'])).numpy();score=prob.mean(2);adequacy=prob.min(2);thresholds=sorted(set([0.,1.000001]+[float(np.nextafter(float(v),np.inf)) for v in adequacy[cal,:2].ravel()]));profiles=[];states={}
  for threshold in thresholds:
   route=[];expanded=[];queries=[]
   for i,r in enumerate(rows):
    k,expand=initial(score[i,:2],adequacy[i,:2],r['answers'][:2],threshold);route.append(2 if expand else k);expanded.append(expand);queries.append(len({s for s in r['answers'][:2] if s.strip()}))
   route=np.array(route);expanded=np.array(expanded);queries=np.array(queries);value=y[np.arange(len(rows)),route];spent=work[:,0]+search+work[:,1]+expanded*work[:,2];calls=3+3*expanded.astype(int)
   compiled='none'
   if threshold==0:spent=work[:,0]+work[:,1];calls=np.full(len(rows),2);compiled='always_JT_no_unused_SEARCH'
   elif threshold>1:spent=reference.copy();calls=np.full(len(rows),5);queries=np.zeros(len(rows),dtype=int);compiled='always_R_no_unused_T_or_verifier'
   count=value[cal].sum(0);dominated=any(np.all(y[cal,k].sum(0)>=count) and fixedcost[k][cal].sum()<=spent[cal].sum() and (np.any(y[cal,k].sum(0)>count) or fixedcost[k][cal].sum()<spent[cal].sum()) for k in range(4));qualifies=bool(count.sum()>=target and spent[cal].sum()<=reference[cal].sum() and not dominated);key=str(threshold);profiles.append(dict(key=key,threshold=threshold,counts=count.tolist(),qualifies=qualifies,dominated_by_cheaper_fixed_token_proxy=bool(dominated),generated_tokens=int(spent[cal].sum()),compiled=compiled));states[key]=(value,route,expanded,spent,calls,queries)
  eligible=[v for v in profiles if v['qualifies']];chosen=max(eligible,key=lambda v:(sum(v['counts']),-v['generated_tokens'])) if eligible else None;summary={}
  if chosen:
   value,route,expanded,spent,calls,queries=states[chosen['key']]
   for label,mask in [('threshold_calibration',cal),('development_check',check),('check_native',check&np.array([r['native'] for r in rows])),('check_chart',check&np.array([not r['native'] for r in rows]))]:
    count=value[mask].sum(0);controls={a:y[mask,k].sum(0).tolist() for k,a in enumerate(ARMS)};summary[label]=dict(n=int(mask.sum()),counts=count.tolist(),controls=controls,avg3_floor=bool(count.sum()>=max(sum(v) for v in controls.values())),generated_tokens=int(spent[mask].sum()),reference_generated_tokens=int(reference[mask].sum()),expansions=int(expanded[mask].sum()),routes=np.bincount(route[mask],minlength=4).tolist(),generation_calls=int(calls[mask].sum()),cached_source_passes=int(queries[mask].sum()))
  result[condition]=dict(chosen=chosen,summary=summary,profiles=profiles)
 atomic(HERE/'results'/(family+'.json'),dict(family=family,conditions=result,primary_condition='honest',no_new_weight_fit=True,one_stop_threshold_on54_clean_training_questions=True,no_verifier_override_after_preserving_SOLVE=True,constant_path_dead_work_removed=True,token_proxy_not_actual_compute=True,no_success_claim=True,previously_inspected_check_is_development=True));print(json.dumps({family:{k:dict(chosen=v['chosen'],summary=v['summary']) for k,v in result.items()}}),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);main(p.parse_args().family)
