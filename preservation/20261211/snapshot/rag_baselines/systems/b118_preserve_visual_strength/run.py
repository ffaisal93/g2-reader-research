#!/usr/bin/env python3
"""Test B47 reading and source-bounded edits while auditing B116-exclusive wins."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT/'experiments/b118_preserve_visual_strength'
PILOT = ROOT/'experiments/b117_preserving_text/pilot'
ARMS = ['b47_direct_notes','b47_preserve_raw','base_source_patch']

SYSTEM = '''You are the final answer editor for document question answering.
Use the supplied answer draft as the default. Correct it only when the supplied evidence
explicitly identifies a contradicting entity, value, row, column, or statement. Do not replace
a complete draft with a shorter answer. Answer every requested part and retain necessary
entities, values, units, comparisons, and explanations. For how/why questions, return a complete
explanatory sentence. If evidence is incomplete, ambiguous, irrelevant, or conflicts without an
explicit binding, preserve the draft. Text is supplementary. Precise visual evidence is primary
for table cells, chart values, labels, row/column bindings, layout, and spatial relationships.
Use text for explicit missing or corrected facts about the same entity, field, and condition.
Missing text does not invalidate visual evidence. Never remove an existing entity or value
unless a source explicitly supplies its replacement. Do not show analysis or use square
brackets. Return exactly one line: final_answer: <complete answer>'''

PATCH_SYSTEM = '''Correct an existing document answer using source-validated textual quotations.
Keep the answer unless a quotation explicitly proves a particular statement or value wrong
about the SAME entity, field, and condition. Precise visual evidence is primary for chart/table
values and row/column bindings. Do not edit merely to rephrase, shorten, or add detail.
Return at most three minimal literal replacements. Every old string must occur exactly once in
the existing answer. Every new string must be copied verbatim from the cited quotation. Keep
all other words and all requested answer parts. A missing, partial, unrelated, or ambiguous
quotation means no edits. Do not remove units, entities, explanations, or requested items.
Return JSON only: {"edits":[{"old":"exact old text","new":"exact source text","rank":1}]}.
If no explicitly justified correction is possible, return {"edits":[]}.'''


def load(path,key='id'):
    return {r[key]:r for p in Path(path).glob('*.json') for r in [json.loads(p.read_text())]}


def post(endpoint,system,content,tokens=192,structured=False):
    import requests
    payload={'model':'qwen35_2b_base','messages':[{'role':'system','content':system},{'role':'user','content':content}],
             'temperature':0,'max_tokens':tokens,'chat_template_kwargs':{'enable_thinking':False}}
    if structured: payload['response_format']={'type':'json_object'}
    for attempt in range(5):
        try:
            start=time.perf_counter(); response=requests.post(endpoint,json=payload,timeout=600); response.raise_for_status()
            result=response.json(); choice=result['choices'][0]
            return choice['message']['content'].strip(),{'finish_reason':choice.get('finish_reason'),'usage':result.get('usage',{}),'latency_seconds':time.perf_counter()-start}
        except requests.RequestException:
            if attempt==4: raise
            time.sleep(2**attempt)


def apply_edits(answer,raw,supports):
    try:
        edits=json.loads(raw[raw.index('{'):raw.rindex('}')+1]).get('edits',[])
    except (ValueError,TypeError,AttributeError): return answer,[],['invalid_json']
    accepted=[]; rejected=[]
    quotes={str(s['rank']):s['quote'] for s in supports}
    if not isinstance(edits,list): return answer,[],['invalid_edits']
    for e in edits[:3]:
        if not isinstance(e,dict): rejected.append('invalid_edit'); continue
        old,new=e.get('old'),e.get('new'); source=quotes.get(str(e.get('rank')),'')
        if not isinstance(old,str) or not isinstance(new,str) or not old.strip() or not new.strip() or old==new:
            rejected.append('empty_or_noop'); continue
        if answer.count(old)!=1:
            rejected.append('old_span_not_unique'); continue
        if ' '.join(new.split()) not in ' '.join(source.split()):
            rejected.append('new_span_not_in_cited_source'); continue
        if len(new)>len(old)+250:
            rejected.append('not_minimal'); continue
        accepted.append(e); answer=answer.replace(old,new,1)
    return answer,accepted,rejected


def generate(args):
    visual=load(ROOT/'experiments/b116_simple_preserving_solver/full/q35/records')
    text=load(ROOT/'experiments/b108_visual_priority_b82_vt_q35_2271/evaluation/records')
    quoted=load(PILOT/'verified_text/records')
    original_retrieval={}
    if args.arm=='b47_preserve_raw':
        for source in (ROOT/'experiments/b109_visdom_b47_generic_2271/retrieval').glob('*/retrieval.jsonl'):
            for line in source.open():
                row=json.loads(line); original_retrieval[row['id']]=row['chunks']
        assert len(original_retrieval)==2271
    manifest=json.loads((PILOT/'MANIFEST.json').read_text())
    ids=sorted(r['id'] for r in manifest)
    ids=[q for i,q in enumerate(ids) if i%args.num_shards==args.shard_index]
    out=EXP/('pilot/'+args.arm+'/records'); out.mkdir(parents=True,exist_ok=True)
    for i,q in enumerate(ids,1):
        path=out/(hashlib.sha256(q.encode()).hexdigest()+'.json')
        if path.exists(): continue
        v,t=visual[q],text[q]; supports=quoted[q]['quote_grounding']['supports']
        draft=v['direct_answer_draft'] if args.arm=='b47_direct_notes' else v['answer']
        meta={}; raw=''; accepted=[]; rejected=[]
        if args.arm=='b47_direct_notes':
            note=t['text_evidence'];
            if re.search(r'evidence:\s*(?:\[\s*)?not found',note,re.I): note='not found'
        elif args.arm=='b47_preserve_raw':
            note='\n\n'.join('Rank {}, document {}, chunk-{}:\n{}'.format(c['rank'],c['document'],c['rank_in_document'],c['text']) for c in original_retrieval[q])
        else:
            note=quoted[q]['text_evidence']
        content='Original question:\n{}\n\nAnswer draft:\n{}\n\nGrounded visual evidence:\n{}\n\nSupplementary textual evidence:\n{}'.format(v['question'],draft,v['evidence'],note)
        if args.arm=='base_source_patch' and not supports:
            answer=draft; meta={'finish_reason':'bypass','usage':{},'latency_seconds':0}
        elif args.arm=='base_source_patch':
            raw,meta=post(args.endpoint,PATCH_SYSTEM,content,256,True)
            answer,accepted,rejected=apply_edits(draft,raw,supports)
            if meta['finish_reason']!='stop': answer=draft; accepted=[]; rejected.append('unfinished_generation')
        else:
            raw,meta=post(args.endpoint,SYSTEM,content)
            found=re.search(r'final_answer\s*:\s*(.*)',raw,re.I|re.S)
            answer=found.group(1).strip() if found else raw
            if answer.startswith('[') and answer.endswith(']'): answer=answer[1:-1].strip()
        row={'id':q,'dataset':v['dataset'],'question':v['question'],'answer':answer,'baseline_b116_answer':v['answer'],
             'input_draft':draft,'visual_evidence':v['evidence'],'text_evidence':note,'solve_response':raw,'generation':meta,
             'arm':args.arm,'model_checkpoint':'base_qwen35_2b' if args.arm=='base_source_patch' else 'optimized_q35_b47_raw',
             'text_retrieval_query':'original_question' if args.arm=='b47_preserve_raw' else 'b82_search',
             'accepted_edits':accepted,'rejected_edits':rejected,'reference_used_by_generation':False}
        tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n'); tmp.replace(path)
        print(json.dumps({'arm':args.arm,'done':i,'total':len(ids),'id':q}),flush=True)


def report():
    baseline=load(ROOT/'experiments/b116_simple_preserving_solver/full/q35/judgments','question_id')
    visdom=load(ROOT/'experiments/b109_visdom_b47_generic_2271/evaluation/judgments/q35','question_id')
    ids={r['id'] for r in json.loads((PILOT/'MANIFEST.json').read_text())}
    groups={name:{q for q in ids if bool(baseline[q]['judge']['correct'])==a and bool(visdom[q]['judge']['correct'])==b} for name,a,b in [('b116_only',True,False),('visdom_only',False,True),('both',True,True),('neither',False,False)]}
    variants={'b116':baseline,'visdom_b47':visdom}
    for a in ['direct_text','b116_text','verified_text']:
        variants['b117_'+a]=load(PILOT/(a+'/judgments'),'question_id')
    for a in ARMS: variants[a]=load(EXP/('pilot/'+a+'/judgments'),'question_id')
    result={'n':len(ids),'group_sizes':{g:len(q) for g,q in groups.items()},'arms':{}}
    for arm,j in variants.items():
        assert ids<=set(j),(arm,len(j))
        scores={'raw':{},'same_answer_consistent':{},'by_group':{}}
        records=None
        if arm in ARMS: records=load(EXP/('pilot/'+arm+'/records'))
        elif arm.startswith('b117_'): records=load(PILOT/(arm[5:]+'/records'))
        effective=dict(j)
        same=set()
        if records is not None:
            same={q for q in ids if records[q]['answer']==records[q]['baseline_b116_answer']}
            for q in same: effective[q]=baseline[q]
        scores['unchanged_answers']=len(same)
        for label,values in [('raw',j),('same_answer_consistent',effective)]:
            for k in ['correct','factually_correct','complete']:
                count=sum(values[q]['judge'][k] for q in ids)
                repairs=sum(values[q]['judge'][k] and not baseline[q]['judge'][k] for q in ids)
                harms=sum(baseline[q]['judge'][k] and not values[q]['judge'][k] for q in ids)
                scores[label][k]={'count':count,'percent':100*count/len(ids),'repairs':repairs,'harms':harms,'net':repairs-harms}
        for name,members in groups.items():
            scores['by_group'][name]={'n':len(members),'raw_correct':sum(j[q]['judge']['correct'] for q in members),'consistent_correct':sum(effective[q]['judge']['correct'] for q in members)}
        result['arms'][arm]=scores
    EXP.mkdir(parents=True,exist_ok=True)
    (EXP/'pilot/RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['generate','report']);p.add_argument('--arm',choices=ARMS);p.add_argument('--endpoint');p.add_argument('--num-shards',type=int,default=1);p.add_argument('--shard-index',type=int,default=0)
    a=p.parse_args()
    if a.action=='report': report()
    else: generate(a)
