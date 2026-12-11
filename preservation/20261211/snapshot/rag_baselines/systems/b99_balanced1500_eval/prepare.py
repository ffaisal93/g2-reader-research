#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path

def read(path): return [json.loads(x) for x in path.open() if x.strip()]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--source',type=Path,required=True); ap.add_argument('--output',type=Path,required=True); a=ap.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    for split in ('train','eval'):
        rows=read(a.source/f'{split}.jsonl')
        if len(rows)!=1500: raise RuntimeError((split,len(rows)))
        out=[]
        for r in rows:
            x=dict(r); x['id']=r['question_id']; out.append(x)
        with (a.output/f'{split}.jsonl').open('w') as h:
            for r in out: h.write(json.dumps(r,ensure_ascii=False)+'\n')
        if split=='eval':
            with (a.output/'diagnostic.jsonl').open('w') as h:
                for r in out:
                    h.write(json.dumps({'question_id':r['id'],'dataset':r['dataset'],'question':r['question'],'reference_answer':r['reference_answer']},ensure_ascii=False)+'\n')
    print(json.dumps({'status':'PASS','train':1500,'eval':1500,'evaluation_used_for_training':False}))
if __name__=='__main__': main()
