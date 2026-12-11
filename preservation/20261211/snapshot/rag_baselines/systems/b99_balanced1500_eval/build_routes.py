#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from systems.b83_guarded_router.policy import reject_b82_output

def load_dir(p):
 out={}
 for f in p.glob('*.json'):
  r=json.loads(f.read_text());out[r['id']]=r
 return out
def load_jsonl(p):return {r['id']:r for r in (json.loads(x) for x in p.open() if x.strip())}
def write(root,name,rows):
 d=root/name/'records';d.mkdir(parents=True,exist_ok=True)
 def one(item):
  q,r=item;(d/f'{q}.json').write_text(json.dumps(r,ensure_ascii=False)+'\n')
 with ThreadPoolExecutor(max_workers=64) as ex:list(ex.map(one,rows.items()))
def answer_record(r,answer,arm):return {'id':r['id'],'dataset':r['dataset'],'question':r['question'],'reference_answer':r['reference_answer'],'answer':answer,'selected_arm':arm}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--family',choices=('q3','q35'),required=True);ap.add_argument('--prompt',type=Path,required=True);ap.add_argument('--trained',type=Path,required=True);ap.add_argument('--selector',type=Path,required=True);ap.add_argument('--taxonomy',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 prompt,trained=load_dir(a.prompt),load_dir(a.trained); tax=load_jsonl(a.taxonomy); sel=load_dir(a.selector); ids=set(prompt)&set(trained)&set(tax)&set(sel)
 if len(ids)!=1500:raise RuntimeError({'aligned':len(ids),'prompt':len(prompt),'trained':len(trained),'taxonomy':len(tax),'selector':len(sel)})
 threshold=.9416541626630937 if a.family=='q3' else .007011796960461977
 arms={f'{a.family}_base':{},f'{a.family}_b47':{},f'{a.family}_b98':{},f'{a.family}_taxonomy':{}}
 counts={'b98_b82':0,'taxonomy_b82':0,'taxonomy_guard_reject':0}
 for q in ids:
  p,t=prompt[q],trained[q]; direct=t['direct_answer_draft']
  arms[f'{a.family}_base'][q]=answer_record(p,p['direct_answer_draft'],'base')
  arms[f'{a.family}_b47'][q]=answer_record(t,direct,'b47')
  use=float(sel[q]['probability_planned'])>=threshold;counts['b98_b82']+=use
  arms[f'{a.family}_b98'][q]=answer_record(t,t['answer'] if use else direct,'b82' if use else 'b47')
  use2=bool(tax[q]['specialist_eligible'])
  if use2:
   finish=t.get('generation',{}).get('solve',{}).get('finish_reason'); reasons=reject_b82_output(t['answer'],finish)
   if reasons:use2=False;counts['taxonomy_guard_reject']+=1
  counts['taxonomy_b82']+=use2
  arms[f'{a.family}_taxonomy'][q]=answer_record(t,t['answer'] if use2 else direct,'b82' if use2 else 'b47')
 for name,rows in arms.items():write(a.output,name,rows)
 report={'status':'PASS','family':a.family,'records':len(ids),'b98_threshold':threshold,**counts};(a.output/f'{a.family}_ROUTES.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':main()
