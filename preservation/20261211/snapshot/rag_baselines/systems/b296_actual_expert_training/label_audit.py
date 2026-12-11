"""Audit FIT annotation coverage and disagreement; disagreement is not truth."""
import json
from collections import Counter,defaultdict
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic,write
HERE=ROOT/'experiments/b296_actual_expert_training'
def main():
 sm=json.loads((HERE/'teacher/SOURCE_MAP.json').read_text());pm=json.loads((HERE/'teacher/PRIMARY_MAP.json').read_text());inputs={r['uid']:r for r in read(HERE/'teacher/source_inputs.jsonl')};counts=defaultdict(Counter);changes=[]
 for key,m in sm.items():
  family,qid=key.split('::',1);path=HERE/'teacher/source'/(m['uid']+'.json');v=json.loads(path.read_text()) if path.exists() else None;labels={x['id']:x for x in v['teacher'].get('candidates',[]) if isinstance(x,dict) and 'id' in x} if v else {};texts={x['id']:x['text'] for x in inputs[m['uid']]['candidates']}
  for arm,cid in m['arms'].items():
   c=counts[family+'/'+arm];c['expected']+=1
   if arm in m['empty_arms']:source=[0,0,0];c['empty_deterministic']+=1
   elif not v:c['source_pending']+=1;continue
   elif not v['annotation_validity'].get(cid):c['source_invalid']+=1;continue
   elif labels.get(cid,{}).get('label_valid') is not True:c['source_unknown']+=1;continue
   else:source=[int(labels[cid][k]) for k in ['correct','factually_correct','complete']];c['source_valid']+=1
   p=HERE/'teacher/primary'/(pm[family+'::'+arm+'::'+qid]+'.json')
   if not p.exists():c['primary_pending']+=1;continue
   primary=json.loads(p.read_text())['judge'];primary=[int(primary[k]) for k in ['correct','factually_correct','complete']];c['both_known']+=1
   for i,k in enumerate(['strict','factual','complete']):c[k+'_disagree']+=int(source[i]!=primary[i]);c[k+'_source_positive']+=source[i];c[k+'_primary_positive']+=primary[i]
   if source!=primary and cid:changes.append(dict(family=family,arm=arm,id=qid,question=inputs[m['uid']]['question'],answer=texts[cid],source_quality=source,primary_quality=primary,source_errors=labels[cid]['errors'],candidate_pages=inputs[m['uid']]['candidate_pages'],policy_chunks=inputs[m['uid']]['policy_chunks'],uid=m['uid'],source_teacher_not_human_gold=True))
 atomic(HERE/'teacher/SOURCE_LABEL_AUDIT.json',dict(coverage={k:dict(v) for k,v in counts.items()},source_groups_expected=len(inputs),source_groups_attempted=sum((HERE/'teacher/source'/(u+'.json')).exists() for u in inputs),teacher_not_human_gold=True,invalid_unknown_never_negative=True,disagreement_not_proof_source_teacher_is_right=True,fit_only=True));write(HERE/'teacher/SOURCE_PRIMARY_DISAGREEMENTS.jsonl',sorted(changes,key=lambda r:(r['id'],r['family'],r['arm'])));print(json.dumps(dict(groups_attempted=sum((HERE/'teacher/source'/(u+'.json')).exists() for u in inputs),groups_expected=len(inputs),disagreements=len(changes))))
if __name__=='__main__':main()
