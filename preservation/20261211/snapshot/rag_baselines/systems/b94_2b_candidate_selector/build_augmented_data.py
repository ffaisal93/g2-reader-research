#!/usr/bin/env python3
"""Combine B94 records with teacher-labeled balanced B90 candidate comparisons."""
from __future__ import annotations
import argparse, hashlib, json, random
from collections import Counter
from pathlib import Path
from build_data import SYSTEM

def read_jsonl(path):return [json.loads(x) for x in path.open() if x.strip()]
def load_jsons(root):return {json.loads(p.read_text())['id']:json.loads(p.read_text()) for p in root.glob('*.json')}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--family',choices=('qwen3','qwen35'),required=True);ap.add_argument('--base-data',type=Path,required=True);ap.add_argument('--metadata',type=Path,required=True);ap.add_argument('--candidates',type=Path,required=True);ap.add_argument('--labels',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--seed',type=int,default=95017);a=ap.parse_args()
    base_train=read_jsonl(a.base_data/'train.jsonl');base_val=read_jsonl(a.base_data/'validation.jsonl')
    meta={r['id']:r for r in read_jsonl(a.metadata)};candidates=load_jsons(a.candidates);labels=load_jsons(a.labels)
    ids=sorted(set(meta)&set(candidates)&set(labels));default='direct' if a.family=='qwen3' else 'planned'
    validation_groups={r['group'] for r in base_val};new_train=[];new_val=[]
    for identifier in ids:
        m,c,l=meta[identifier],candidates[identifier],labels[identifier];route=l['label']['choice'];group=str(m.get('document_id') or identifier)
        use_validation=group in validation_groups or (int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%100<18)
        weight=1 if use_validation else (4 if route!=default else 1)
        taxonomy=json.dumps({k:m[k] for k in ('planning_structure','answer_cardinality','terminal_operation','question_form')},sort_keys=True)
        for copy in range(weight):
            for swap in (False,True):
                ordered=[('direct',str(c.get('direct_answer_draft','')).strip()),('planned',str(c.get('answer','')).strip())]
                if swap:ordered.reverse()
                blocks=[];target=None
                for letter,(origin,answer) in zip(('A','B'),ordered):
                    blocks.append(f'CANDIDATE {letter} ({origin}):\n{answer}')
                    if origin==route:target=letter
                user=(f'MODEL FAMILY: {a.family}\nQUESTION TAXONOMY: {taxonomy}\n\nQUESTION:\n{c["question"]}\n\n'+'\n\n'.join(blocks)+f'\n\nUNTRUSTED PLANNED EVIDENCE:\n{c.get("evidence","")}\n\nPLANNED LOCATION NOTE:\n{c.get("locate","")}\n\nWhich candidate is better? Return exactly A or B.')
                row={'id':identifier,'group':group,'swap':swap,'preferred_route':route,'label_source':'balanced_27b_reference_teacher','messages':[{'role':'system','content':SYSTEM},{'role':'user','content':user},{'role':'assistant','content':target}]}
                (new_val if use_validation else new_train).append(row)
    train=base_train+new_train;validation=base_val+new_val;random.Random(a.seed).shuffle(train);random.Random(a.seed+1).shuffle(validation)
    a.output.mkdir(parents=True,exist_ok=True)
    for name,rows in [('train',train),('validation',validation)]:
        with (a.output/f'{name}.jsonl').open('w') as h:
            for r in rows:h.write(json.dumps(r,ensure_ascii=False)+'\n')
    report={'status':'PASS','family':a.family,'balanced_aligned':len(ids),'base_train':len(base_train),'added_train':len(new_train),'base_validation':len(base_val),'added_validation':len(new_val),'balanced_route_counts':dict(Counter(labels[i]['label']['choice'] for i in ids)),'train_records':len(train),'validation_records':len(validation)}
    (a.output/'MANIFEST.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
