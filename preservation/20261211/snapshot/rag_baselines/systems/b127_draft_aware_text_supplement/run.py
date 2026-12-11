#!/usr/bin/env python3
"""Text grounding sees the direct draft and supplies only missing requested facts."""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
import re
import time
from pathlib import Path
from collections import Counter
from systems.b126_b116_text_supplement.run import ROOT, SOLVER, MODELS, DISPLAY_NAMES, post, atomic, load, metrics

EXP=ROOT/'experiments/b127_draft_aware_text_supplement'
CONTROL=ROOT/'experiments/b126_b116_text_supplement'
TEXT_SYSTEM='''You are a textual evidence grounder supplying missing information to a visual answer.
You receive the original question, a direct visual answer draft, and retrieved document chunks.
Identify only explicitly requested answer items that the draft leaves unanswered. Extract
source facts for those missing items only, preserving the same entity, field, year, condition,
unit, and comparison bindings. An already answered item is not missing merely because text
gives a different value, interpretation, more detail, or additional background. Do not correct,
replace, reinterpret, or repeat existing draft answers. Do not answer a different question.
Do not invent omissions or infer unsupported source facts. If the question requests an
explanation and the draft omits it, relevant explanatory source facts may supplement it.
If every requested item is already answered, or chunks do not support a missing requested
item, return evidence: no additional requested information and reference: none.
Otherwise return concise evidence for the missing requested items only. Do not produce a
complete replacement answer, long reasoning, or the final calculation. Return exactly:
evidence: <supported missing facts, or no additional requested information>
reference: <supporting document and chunk identifiers, or none>'''

def prepare():
    (EXP/'logs').mkdir(parents=True,exist_ok=True)
    (EXP/'TEXT_PROMPT.txt').write_text(TEXT_SYSTEM+'\n');(EXP/'SOLVER_PROMPT.txt').write_text(SOLVER+'\n')
    atomic(EXP/'MANIFEST.json',{'questions_per_family':2271,'families':MODELS,'text_tokens':512,'solver_tokens':512,
        'changed_component':'text GROUND prompt and inclusion of the cached direct draft in its user input',
        'fixed_components':'same cached direct draft, visual note, SEARCH, top-five BM25 chunks and exact B126 solver',
        'text_role':'supply only explicitly requested information absent from the direct visual draft',
        'no_new_roles':True,'thinking':False,'reference_used_by_generation':False,
        'text_prompt_sha256':hashlib.sha256(TEXT_SYSTEM.encode()).hexdigest(),'solver_prompt_sha256':hashlib.sha256(SOLVER.encode()).hexdigest()})

def generate(a):
    rows=[json.loads(l) for l in (CONTROL/('data/'+a.family+'.jsonl')).open()]
    rows=[r for i,r in enumerate(rows) if i%a.num_shards==a.shard_index]
    def request(system,user):
        start=time.perf_counter();v=post(a.endpoint,{'model':'base','messages':[{'role':'system','content':system},{'role':'user','content':user}],
            'temperature':0,'max_tokens':512,'chat_template_kwargs':{'enable_thinking':False}})
        c=v['choices'][0]
        return c['message']['content'].strip(),{'finish_reason':c.get('finish_reason'),'usage':v.get('usage',{}),'latency_seconds':time.perf_counter()-start}
    def one(r):
        q=r['id'];stem=hashlib.sha256(q.encode()).hexdigest()+'.json'
        dest=EXP/('evaluation/'+a.family+'/records')/stem
        if dest.exists():return q
        tp=EXP/('evaluation/'+a.family+'/text/records')/stem
        if tp.exists():tr=json.loads(tp.read_text());text=tr['text_evidence'];tm=tr['generation']
        else:
            context='\n\n'.join('Rank {}, document {}, chunk-{}:\n{}'.format(c['rank'],c['document'],c['rank_in_document'],c['text']) for c in r['retrieved_chunks'])
            user='Original question:\n{}\n\nDirect visual answer draft:\n{}\n\nRetrieved chunks:\n{}'.format(r['question'],r['direct_answer_draft'],context)
            text,tm=request(TEXT_SYSTEM,user)
            atomic(tp,{'id':q,'dataset':r['dataset'],'question':r['question'],'text_evidence':text,'generation':tm,
                'source_chunks_sha256':hashlib.sha256(context.encode()).hexdigest(),'reference_used_by_generation':False})
        user='Original question:\n{}\n\nDirect visual answer draft:\n{}\n\nGrounded evidence note:\n{}\n\nSupplementary textual evidence (missing requested items only):\n{}'.format(r['question'],r['direct_answer_draft'],r['visual_evidence'],text)
        raw,gm=request(SOLVER,user)
        found=re.search(r'final_answer\s*:\s*(.*)',raw,re.I|re.S);answer=(found.group(1) if found else raw).strip()
        if answer.startswith('[') and answer.endswith(']'):answer=answer[1:-1].strip()
        atomic(dest,{'id':q,'dataset':r['dataset'],'question':r['question'],'answer':answer,'solve_response':raw,
            'arm':'draft_aware_text512','family':a.family,'checkpoint':MODELS[a.family],
            'direct_answer_draft':r['direct_answer_draft'],'visual_evidence':r['visual_evidence'],'text_evidence':text,
            'visual_page_ids':r['visual_page_ids'],'source_visual_sha256':hashlib.sha256((r['direct_answer_draft']+'\n'+r['visual_evidence']).encode()).hexdigest(),
            'generation':{'text':tm,'solve':gm},'text_tokens':512,'solver_tokens':512,'reference_used_by_generation':False})
        return q
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i,q in enumerate(pool.map(one,rows),1):print(json.dumps({'done':i,'total':len(rows),'id':q,'family':a.family}),flush=True)

def report():
    out={'n':2271,'status':'complete','families':{}}
    old={r.get('id',r.get('question_id')) for l in (ROOT/'experiments/b82_modular_agent/data/complete1514.jsonl').open() for r in [json.loads(l)]}
    pilot={r['id'] for r in json.loads((ROOT/'experiments/b117_preserving_text/pilot/MANIFEST.json').read_text())}
    lines=['# Draft-aware textual supplementation of B116','',
        'Full 2,271-question benchmark, base models only. Direct visual drafts, visual grounding, SEARCH and BM25 chunks are unchanged. Text GROUND sees the direct draft and emits only evidence for missing requested information. The final solver is exactly the same missing-information-only 512-token solver used in B126. Both textual grounding and final solver have 512-token output caps; thinking is off. Frozen Qwen3.5-27B judge.','']
    for f in MODELS:
        preds=load(EXP/('evaluation/'+f+'/records'));j=load(EXP/('evaluation/'+f+'/judgments'),'question_id')
        baseline=load(CONTROL/('evaluation/'+f+'/visual_only_512/judgments'),'question_id')
        assert set(preds)==set(j)==set(baseline) and len(j)==2271
        scores=metrics(j.values())
        scores['scopes']={'original1514':metrics(r for q,r in j.items() if q in old),'new757':metrics(r for q,r in j.items() if q not in old),
            'pilot200':metrics(r for q,r in j.items() if q in pilot),'remaining2071':metrics(r for q,r in j.items() if q not in pilot)}
        scores['by_dataset']={d:metrics(r for r in j.values() if r['dataset']==d) for d in sorted({r['dataset'] for r in j.values()})}
        scores['vs_visual512']={k:{'repairs':sum(j[q]['judge'][k] and not baseline[q]['judge'][k] for q in j),
            'harms':sum(baseline[q]['judge'][k] and not j[q]['judge'][k] for q in j)} for k in ['correct','factually_correct','complete']}
        scores['finish_reasons']={s:dict(Counter(r['generation'][s]['finish_reason'] for r in preds.values())) for s in ['text','solve']}
        scores['no_additional_information']=sum('no additional requested information' in r['text_evidence'].lower() for r in preds.values())
        basepreds=load(CONTROL/('evaluation/'+f+'/visual_only_512/records'))
        identical={q for q in j if preds[q]['answer'].strip()==basepreds[q]['answer'].strip()}
        scores['identical_to_visual512']={'n':len(identical),'strict_judge_disagreements':sum(j[q]['judge']['correct']!=baseline[q]['judge']['correct'] for q in identical)}
        out['families'][f]=scores
        lines+=['## '+f,'','| System | Strict | Factual | Complete | Average |','|---|---:|---:|---:|---:|']
        variants=[('draft_aware_text512',scores)]
        for arm in ['visual_only_512','cached_text384','regenerated_text512']:
            jj=load(CONTROL/('evaluation/'+f+'/'+arm+'/judgments'),'question_id');assert set(jj)==set(j)
            variants.append((arm,metrics(jj.values())))
        for label,s in sorted(variants,key=lambda p:p[1]['average']):
            lines.append('| '+DISPLAY_NAMES.get(label,label)+' | '+' | '.join('{:.2f}% ({})'.format(s[k]['percent'],s[k]['count']) for k in ['correct','factually_correct','complete'])+' | {:.2f}% |'.format(s['average']))
        lines+=['']
    atomic(EXP/'RESULTS.json',out);(EXP/'RESULTS.md').write_text('\n'.join(lines)+'\n');print(json.dumps(out,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','generate','report']);p.add_argument('--family',choices=list(MODELS));p.add_argument('--endpoint');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=80);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='generate':generate(a)
    else:report()
