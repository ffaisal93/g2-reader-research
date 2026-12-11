#!/usr/bin/env python3
"""Use the offline 27B teacher and trusted training references to label candidate pairs."""
from __future__ import annotations
import argparse, concurrent.futures, json, re, time
from pathlib import Path
import requests

SYSTEM="""You label training examples for an answer selector. Given a document question, its trusted
reference answer, a direct candidate, a planned candidate, and an untrusted planned evidence note,
choose the candidate that best matches the reference while being factually correct, complete, direct,
and concise. Return JSON only: {"choice":"direct" or "planned","confidence":0 to 1,
"reason":"brief discriminative reason"}. If both are equally correct or equally wrong, choose the stated
family default. Do not reward a candidate merely for being longer."""

def post(endpoint,payload):
    last=None
    for attempt in range(5):
        try:r=requests.post(endpoint,json=payload,timeout=600);r.raise_for_status();return r.json()
        except requests.RequestException as e:last=e;time.sleep(2**attempt)
    raise RuntimeError(last)

def parse(raw,default):
    try:value=json.loads(raw)
    except json.JSONDecodeError:
        m=re.search(r'\{.*\}',raw,re.S);value=json.loads(m.group(0)) if m else {}
    choice=str(value.get('choice',default)).lower()
    if choice not in {'direct','planned'}:choice=default
    try:confidence=max(0,min(1,float(value.get('confidence',0))))
    except (TypeError,ValueError):confidence=0
    return {'choice':choice,'confidence':confidence,'reason':str(value.get('reason',''))}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--family',choices=('qwen3','qwen35'),required=True);ap.add_argument('--records',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--endpoint',required=True);ap.add_argument('--workers',type=int,default=8);a=ap.parse_args()
    rows=[json.loads(p.read_text()) for p in sorted(a.records.glob('*.json'))];a.output.mkdir(parents=True,exist_ok=True);default='direct' if a.family=='qwen3' else 'planned'
    def one(row):
        dest=a.output/f"{row['id']}.json"
        if dest.exists():return {'status':'cached','id':row['id']}
        prompt=(f"Family default: {default}\nQUESTION:\n{row['question']}\n\nTRUSTED REFERENCE:\n{row['reference_answer']}\n\n"
                f"DIRECT CANDIDATE:\n{row.get('direct_answer_draft','')}\n\nPLANNED CANDIDATE:\n{row.get('answer','')}\n\n"
                f"UNTRUSTED PLANNED EVIDENCE:\n{row.get('evidence','')}")
        req={'model':'Qwen3.5-27B','messages':[{'role':'system','content':SYSTEM},{'role':'user','content':prompt}],
             'temperature':0,'max_tokens':160,'chat_template_kwargs':{'enable_thinking':False},'response_format':{'type':'json_object'}}
        payload=post(a.endpoint,req);raw=payload['choices'][0]['message']['content'];label=parse(raw,default)
        out={'id':row['id'],'family':a.family,'question':row['question'],'reference_answer':row['reference_answer'],
             'label':label,'direct_answer':row.get('direct_answer_draft',''),'planned_answer':row.get('answer',''),
             'evidence':row.get('evidence',''),'locate':row.get('locate',''),'raw':raw}
        tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');tmp.replace(dest);return {'status':'labeled','id':row['id'],'choice':label['choice']}
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for n,r in enumerate(pool.map(one,rows),1):print(json.dumps({'done':n,'total':len(rows),**r}),flush=True)
if __name__=='__main__':main()
