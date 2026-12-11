import json,hashlib
from collections import Counter
from systems.b152_repair_coverage.prepare import ROOT,HERE
from systems.b138_state_aware_cascade.runner import atomic
KEYS=['correct','factually_correct','complete']
def main():
 parents=list(map(json.loads,(HERE/'parents.jsonl').read_text().splitlines()));lookup={(r['family'],r['id']):r for r in parents};mapping=json.loads((HERE/'primary/MAP.json').read_text());new={f:[] for f in ['q3','q35','gemma4_e4b']};audit={f:Counter() for f in new}
 for stem,m in mapping.items():
  v=json.loads((HERE/'replay'/f'{stem}.json').read_text());r=lookup[(v['family'],v['id'])];grade={s:[int(json.loads((HERE/'primary/judgments'/f'anonymous__{uid}.json').read_text())['judge'][k]) for k in KEYS] for s,uid in m.items()};audit[v['family']]['replayed']+=1
  if all(grade['full']) and not all(grade['draft']):
   new[v['family']].append({**r,'id':stem,'draft':v['draft'],'target':'B','first_score':grade['draft'],'full_score':grade['full'],'augmentation':'teacher_minimal_error_replayed_and_repaired','parent_id':r['id']});audit[v['family']]['verified_recoverable_B']+=1
 for r in parents:
  # Synthetic positive is explicitly the corrected, previously verified full answer.
  new[r['family']].append({**r,'id':r['family']+'_'+r['id']+'_corrected','draft':r['verified_answer'],'target':'A','first_score':[1,1,1],'full_score':[1,1,1],'augmentation':'verified_full_answer_as_corrected_draft','parent_id':r['id']})
 for family in new:
  old=list(map(json.loads,(ROOT/'experiments/b151_evidence_value_policy/data'/f'{family}.jsonl').read_text().splitlines()));blocked={r['source_group_id'] for r in old if r['cascade_split']=='calibration'};assert all(r['cascade_split']=='fit' and r['source_group_id'] not in blocked for r in new[family]);rows=old+new[family];dest=HERE/'data'/f'{family}.jsonl';dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows));audit[family]['synthetic_corrected_A']=sum(r['target']=='A' for r in new[family]);audit[family]['all_fit_B']=sum(r['cascade_split']=='fit' and r['target']=='B' for r in rows);audit[family]['eligible_fit_continue_B']=sum(r['cascade_split']=='fit' and bool(r['draft'].strip()) and r['target']=='B' for r in rows);audit[family]['empty_drafts_excluded_from_training']=sum(r['cascade_split']=='fit' and not r['draft'].strip() for r in rows);audit[family]['all_fit_A']=sum(r['cascade_split']=='fit' and r['target']=='A' and r['draft'].strip()!='' for r in rows)
 atomic(HERE/'DATA_AUDIT.json',{'models':audit,'calibration_unchanged':True,'new_evaluation_used':False,'teacher_outputs_are_not_labels_until_replayed_and_graded':True,'synthetic_positive_origin':'Verified full solver answer used as corrected draft; not an independent direct-reader prediction.'});print(json.dumps(audit),flush=True)
if __name__=='__main__':main()
