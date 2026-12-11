#!/usr/bin/env python3
"""Generate targeted, page-grounded router questions with the 27B teacher."""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, json, re, time
from pathlib import Path
import requests
from systems.b82_modular_agent.run_modular_eval import visual_content

CATEGORIES = ["arithmetic", "counting_aggregation", "pair_mixed", "pair_explanation",
              "numerical_retrieval", "calculation_keyword_retrieval", "verification"]
SYSTEM = """You create grounded document QA examples for training a routing classifier.
Use only information visibly supported by the supplied pages. Return JSON only.
For each requested category, create at most one question with a concise reference answer.
Do not paraphrase the supplied original question. Do not use outside knowledge.

Categories:
arithmetic: derive one numeric result by difference, sum, ratio, average, percentage, increase, or decrease.
counting_aggregation: count qualifying visible items.
pair_mixed: request exactly two final items that require different terminal operations.
pair_explanation: request exactly two final items, one being an explanation or interpretation.
numerical_retrieval: directly transcribe a number without calculation; this is a hard negative for arithmetic.
calculation_keyword_retrieval: directly retrieve a value from a row/header containing words such as total, average,
margin, or difference, without performing a new calculation.
verification: decide whether a visible proposition is supported and briefly identify the supporting fact.

Return {"items":[...]}. Each item must contain category, question, reference_answer,
relevant_page_ids (using image_1 etc.), grounding_quote_or_values, and supported=true.
If the pages cannot support a requested category, return an item with that category and supported=false.
Questions must be natural, independently gradable, and answerable from the supplied pages."""

def post(endpoint,payload):
    last=None
    for attempt in range(5):
        try:
            r=requests.post(endpoint,json=payload,timeout=900);r.raise_for_status();return r.json()
        except requests.RequestException as e:last=e;time.sleep(2**attempt)
    raise RuntimeError(last)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--endpoint',required=True);ap.add_argument('--shard-index',type=int,required=True);ap.add_argument('--num-shards',type=int,required=True);ap.add_argument('--workers',type=int,default=8)
    a=ap.parse_args();rows=[json.loads(x) for x in a.data.open() if x.strip()];rows=[x for i,x in enumerate(rows) if i%a.num_shards==a.shard_index];a.output.mkdir(parents=True,exist_ok=True)
    def work(row):
        dest=a.output/f"{row['id']}.json"
        if dest.exists():return {'status':'cached','id':row['id']}
        start=int(hashlib.sha256(row['id'].encode()).hexdigest()[:8],16)%len(CATEGORIES)
        requested=[CATEGORIES[(start+i)%len(CATEGORIES)] for i in range(2)]
        tail=(f"Original question to avoid paraphrasing: {row['question']}\nOriginal answer: {row['reference_answer']}\n"
              f"Requested categories: {', '.join(requested)}")
        payload={'model':'Qwen3.5-27B','messages':[{'role':'system','content':SYSTEM},{'role':'user','content':visual_content(row['candidate_pages'],tail,1_003_520)}],
                 'temperature':0.2,'seed':89000+start,'max_tokens':600,'chat_template_kwargs':{'enable_thinking':False},'response_format':{'type':'json_object'}}
        response=post(a.endpoint,payload);choice=response['choices'][0];raw=choice['message']['content'].strip()
        try:value=json.loads(raw)
        except json.JSONDecodeError:
            m=re.search(r'\{.*\}',raw,re.S)
            try:
                value=json.loads(m.group(0)) if m else {'items':[]}
            except json.JSONDecodeError:
                value={'items':[]}
        items=value.get('items',[]);clean=[]
        for idx,item in enumerate(items[:2]):
            if not isinstance(item,dict) or item.get('category') not in requested:continue
            item['candidate_id']=f"{row['id']}__g{idx}";clean.append(item)
        out={'seed_id':row['id'],'dataset':row['dataset'],'document_id':row['document_id'],'candidate_pages':row['candidate_pages'],
             'requested_categories':requested,'items':clean,'raw_output':raw,'usage':response.get('usage',{}),'finish_reason':choice.get('finish_reason')}
        tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');tmp.replace(dest);return {'status':'generated','id':row['id'],'items':len(clean)}
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for n,r in enumerate(pool.map(work,rows),1):print(json.dumps({'done':n,'total':len(rows),**r}),flush=True)
if __name__=='__main__':main()
