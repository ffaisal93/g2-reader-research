"""Separate expansion errors from post-generation ranking errors; no fitting."""
import json
from pathlib import Path
import numpy as np
import torch
from systems.b156_native_source_clean_policy.native import ROOT,atomic
from systems.b304_bounded_portfolio.data import observations,fit_work
from systems.b304_bounded_portfolio.run import act

def main():
 headroot=ROOT/'experiments/b302_consistent_source_repair';fore=headroot/'forecasts_generation';results={}
 for family in ['q3','q35','gemma4_e4b']:
  rows=observations(family);cal=np.array([r['subset']!='check' for r in rows]);y=np.array([r['quality'] for r in rows]);v=y.mean(2)
  config=json.loads((headroot/'calibration/deployment'/(family+'.json')).read_text());name=config['readout'];feat='frozen' if name=='frozen_source' else 'adapted';h=torch.load(headroot/'training'/family/(name+'_head.pt'),weights_only=True);x=np.array([r['source_features'][feat] for r in rows]);p=torch.sigmoid(torch.nn.functional.linear(torch.tensor(x,dtype=h['weight'].dtype),h['weight'],h['bias'])).numpy();u=p.min(2) if config['reduction']=='minimum' else p.mean(2)
  gh=torch.load(fore/'training'/family/'generation_source.pt',weights_only=True);g=torch.nn.functional.linear(torch.tensor(np.array([r['generation_state'] for r in rows]),dtype=gh['weight'].dtype),gh['weight'],gh['bias']).numpy()
  picked=act(g,fit_work(family),0);rr=np.arange(len(rows));best=np.argmax(v,1);best_u=np.argmax(u,1);out={}
  for label,mask in [('calibration',cal),('development_check',~cal)]:
   actual=np.where(u[rr,picked]>u[:,0],picked,0)
   for i,r in enumerate(rows):
    if not r['answers'][picked[i]].strip():actual[i]=0
   best_in_pair=np.where(v[rr,picked]>v[:,0],picked,0)
   out[label]=dict(n=int(mask.sum()),J=y[mask,0].sum(0).tolist(),best_observed_Avg3_oracle=y[rr,best][mask].sum(0).tolist(),all_observed_source_ranking=y[rr,best_u][mask].sum(0).tolist(),predicted_expansion_perfect_pair_selector=y[rr,best_in_pair][mask].sum(0).tolist(),predicted_expansion_source_pair_selector=y[rr,actual][mask].sum(0).tolist(),missed_available_improvements=int(((v[rr,best]>v[:,0])&(v[rr,picked]<=v[:,0])&mask).sum()),damaging_pair_replacements=int(((v[rr,actual]<v[:,0])&mask).sum()),rejected_beneficial_alternatives=int(((v[rr,picked]>v[:,0])&(actual==0)&mask).sum()),no_check_used_for_configuration=True)
  results[family]=out
 atomic(ROOT/'experiments/b304_bounded_portfolio/ERROR_DECOMPOSITION.json',results);print(json.dumps(results))
if __name__=='__main__':main()
