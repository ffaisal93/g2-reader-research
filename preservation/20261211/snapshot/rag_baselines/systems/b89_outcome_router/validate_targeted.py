#!/usr/bin/env python3
"""Visually validate teacher-generated grounded routing questions."""
from __future__ import annotations
import argparse,concurrent.futures,json,re,time
from pathlib import Path
import requests
from systems.b82_modular_agent.run_modular_eval import visual_content
SYSTEM="""Validate a generated document question using only the supplied pages. Return JSON only with booleans:
question_answerable, reference_answer_correct, category_correct, distinct_from_original_style, plus a rationale under 20 words.
Be strict about numerical calculations, requested answer count, and whether every answer part is visibly supported."""
def post(endpoint,payload):
 last=None
 for i in range(5):
  try:r=requests.post(endpoint,json=payload,timeout=900);r.raise_for_status();return r.json()
  except requests.RequestException as e:last=e;time.sleep(2**i)
 raise RuntimeError(last)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--generated',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--endpoint',required=True);ap.add_argument('--shard-index',type=int,required=True);ap.add_argument('--num-shards',type=int,required=True);ap.add_argument('--workers',type=int,default=8);a=ap.parse_args()
 candidates=[]
 for p in sorted(a.generated.glob('*.json')):
  source=json.loads(p.read_text())
  for item in source['items']:
   if item.get('supported') is True:candidates.append((source,item))
 candidates=[x for i,x in enumerate(candidates) if i%a.num_shards==a.shard_index];a.output.mkdir(parents=True,exist_ok=True)
 def work(pair):
  source,item=pair;dest=a.output/f"{item['candidate_id']}.json"
  if dest.exists():return {'status':'cached','id':item['candidate_id']}
  tail=(f"Claimed category: {item['category']}\nGenerated question: {item.get('question','')}\n"
        f"Reference answer: {item.get('reference_answer','')}\nClaimed grounding: {item.get('grounding_quote_or_values','')}")
  payload={'model':'Qwen3.5-27B','messages':[{'role':'system','content':SYSTEM},{'role':'user','content':visual_content(source['candidate_pages'],tail,1_003_520)}],
           'temperature':0,'max_tokens':96,'chat_template_kwargs':{'enable_thinking':False},'response_format':{'type':'json_object'}}
  response=post(a.endpoint,payload);raw=response['choices'][0]['message']['content'].strip()
  try:v=json.loads(raw)
  except json.JSONDecodeError:
   m=re.search(r'\{.*\}',raw,re.S)
   try:v=json.loads(m.group(0)) if m else {}
   except json.JSONDecodeError:v={}
  keys=['question_answerable','reference_answer_correct','category_correct','distinct_from_original_style'];passed=all(v.get(k) is True for k in keys)
  out={'candidate_id':item['candidate_id'],'seed_id':source['seed_id'],'dataset':source['dataset'],'document_id':source['document_id'],'candidate_pages':source['candidate_pages'],
       'category':item['category'],'question':item.get('question'),'reference_answer':item.get('reference_answer'),'relevant_page_ids':item.get('relevant_page_ids',[]),
       'grounding_quote_or_values':item.get('grounding_quote_or_values'),'validation':v,'passed':passed,'raw_output':raw}
  tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');tmp.replace(dest);return {'status':'generated','id':item['candidate_id'],'passed':passed}
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
  for n,r in enumerate(pool.map(work,candidates),1):print(json.dumps({'done':n,'total':len(candidates),**r}),flush=True)
if __name__=='__main__':main()
