#!/usr/bin/env python3
import json,glob,argparse
from pathlib import Path
ap=argparse.ArgumentParser();ap.add_argument('--experiment',type=Path,required=True);a=ap.parse_args();e=a.experiment
meta={r['id']:r for r in map(json.loads,open(e/'data/train.jsonl'))}
def load(p):
 d={}
 for f in p.glob('*.json'):
  r=json.load(open(f));d[r['id']]=r
 return d
p=load(e/'evaluation/q35_prompt_b82_train/records');t=load(e/'evaluation/q35_trained_b82_train/records')
ids=set(meta)&set(p)&set(t)
if len(ids)!=1500:raise RuntimeError({'aligned':len(ids),'meta':len(meta),'prompt':len(p),'trained':len(t)})
for arm in ['train_base','train_b82']:(e/f'evaluation/arms/{arm}/records').mkdir(parents=True,exist_ok=True)
(e/'training/pairs').mkdir(parents=True,exist_ok=True)
with open(e/'data/train_diagnostic.jsonl','w') as h:
 for q in meta:
  m=meta[q];h.write(json.dumps({'question_id':q,'dataset':m['dataset'],'question':m['question'],'reference_answer':m['reference_answer']},ensure_ascii=False)+'\n')
  base=p[q]['direct_answer_draft'];b82=t[q]['answer']
  common={'id':q,'dataset':m['dataset'],'question':m['question'],'reference_answer':m['reference_answer']}
  (e/f'evaluation/arms/train_base/records/{q}.json').write_text(json.dumps({**common,'answer':base,'selected_arm':'base'},ensure_ascii=False)+'\n')
  (e/f'evaluation/arms/train_b82/records/{q}.json').write_text(json.dumps({**common,'answer':b82,'selected_arm':'b82'},ensure_ascii=False)+'\n')
  pair={**t[q],'direct_answer_draft':base,'base_answer':base,'b82_answer':b82,'document_id':m.get('document_id'),'planning_structure':m['planning_structure'],'answer_cardinality':m['answer_cardinality'],'terminal_operation':m['terminal_operation'],'question_form':m['question_form']}
  (e/f'training/pairs/{q}.json').write_text(json.dumps(pair,ensure_ascii=False)+'\n')
print(json.dumps({'status':'PASS','records':len(ids)}))
