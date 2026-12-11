"""Outcome-blind source-component split of the clean134 training/dev pool."""
import hashlib,json
from collections import defaultdict,Counter
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
HERE=ROOT/'experiments/b315_honest_score_correction';DATA=ROOT/'experiments/b297_expert_readout_repair';EXTRA=ROOT/'experiments/b298_expanded_source_calibration'
def main():
 s=json.loads((ROOT/'experiments/b292_trained_source_critic/CALIBRATION_SPLIT.json').read_text());rows=[r for r in read(DATA/'inputs/q3.jsonl') if r['id'] in s['selection_ids']]+read(EXTRA/'inputs/q3.jsonl');assert len(rows)==134;parent=list(range(134))
 def find(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 docs=[];seen={};strata=[]
 for i,r in enumerate(rows):
  d={str(v.get('document_id',v.get('document',''))).removeprefix('all::') for v in r['candidate_pages']+r['policy_chunks']};assert '' not in d;docs.append(d);strata.append('chart' if r['curriculum']=='human_chart_train' else r['stratum'])
  for doc in d:
   if doc in seen:parent[find(i)]=find(seen[doc])
   else:seen[doc]=i
 components=defaultdict(list)
 for i in range(134):components[find(i)].append(i)
 components=sorted(components.values(),key=lambda ii:hashlib.sha256('|'.join(sorted(rows[i]['id'] for i in ii)).encode()).hexdigest());names=['prose','figure_or_table','chart'];dp={(0,0,0):()}
 for k,ii in enumerate(components):
  count=tuple(sum(strata[i]==g for i in ii) for g in names)
  for state,subset in list(dp.items()):
   updated=tuple(a+b for a,b in zip(state,count))
   if sum(updated)>74:continue
   if updated not in dp:dp[updated]=subset+(k,)
 eligible=[v for v in dp if 45<=sum(v)<=74 and min(v)>=12];assert eligible
 key=min(eligible,key=lambda v:(sum(abs(v[i]-18) for i in range(3)),abs(sum(v)-54),v));selected={i for k in dp[key] for i in components[k]};fit=[i for i in range(134) if i not in selected];cal=sorted(selected);fitdocs=set().union(*(docs[i] for i in fit));caldocs=set().union(*(docs[i] for i in cal));assert not fitdocs&caldocs
 out=dict(meta_fit_ids=[rows[i]['id'] for i in fit],threshold_calibration_ids=[rows[i]['id'] for i in cal],meta_fit_strata=dict(Counter(strata[i] for i in fit)),threshold_calibration_strata=dict(Counter(strata[i] for i in cal)),source_components=len(components),actual_page_and_scoped_chunk_source_overlap=0,no_question_or_answer_outcome_used_for_split=True,critic_encoder_never_fitted_these_sources=True,all_public_train_dev_only=True,previously_inspected_development_pool_not_fresh_confirmation=True,rule='Metadata-only component subset nearest18 questions/stratum, minimum12/stratum and45..74 total; hashed deterministic component order.',source_manifest_sha256=hashlib.sha256(json.dumps([dict(id=r['id'],sources=sorted(d)) for r,d in zip(rows,docs)],sort_keys=True).encode()).hexdigest());atomic(HERE/'SPLIT.json',out);print(json.dumps({k:v for k,v in out.items() if not k.endswith('_ids')}))
if __name__=='__main__':main()
