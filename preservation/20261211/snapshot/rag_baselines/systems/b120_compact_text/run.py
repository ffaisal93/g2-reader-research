#!/usr/bin/env python3
"""Answer-first textual reading under the unchanged 512-token limit."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
EXP=ROOT/'experiments/b120_compact_text'
PILOT=ROOT/'experiments/b117_preserving_text/pilot'

TEXT_SYSTEM='''Answer the question using the supplied retrieved document chunks.
Put the complete answer first, then concise supporting evidence and source references.
Be concise enough to finish within 512 output tokens. Include every requested answer item,
name, value, unit, condition, and comparison needed for a correct answer. Perform required
arithmetic, counting, comparison, or synthesis. You may paraphrase and combine facts across
chunks. Include a short calculation or explanation when it is needed to understand the answer.
Do not spend the budget on long reasoning, repeating chunks, or irrelevant background.
Preserve table row/column associations and distinguish the entities and years being compared.
If the answer cannot be established, say not found, but still report any relevant partial facts.
Return this format without square brackets:
answer: complete answer, or not found
evidence: concise facts supporting the answer or relevant partial facts
reference: source document and chunk identifiers'''

SOLVE_SYSTEM='''You are the final answer editor for document question answering.
You receive the original question, a visual answer draft, grounded visual evidence, and a
supplementary text answer with its evidence. Use the visual draft as the default. Correct it
only when supplied evidence explicitly identifies a contradicting entity, value, row, column,
or statement. Text may also supply missing requested facts when it explicitly supports the same
entity, condition, and field. Do not replace a complete draft with a shorter answer. Answer
every requested part and retain necessary entities, values, units, comparisons, and explanations.
For how/why questions, return a complete explanatory sentence. Prefer precise visual evidence
for table cells, chart values, labels, row/column bindings, layout, and spatial relations.
Ignore irrelevant or unsupported text. A text answer of not found does not invalidate a visual
answer; relevant partial textual facts may still fill missing requested parts. If evidence is
incomplete, ambiguous, or conflicts without an explicit binding, preserve the visual draft.
Do not show analysis and do not use square brackets. Return exactly one line beginning with:
final_answer: <complete answer>'''


def load(path,key='id'):
    return {r[key]:r for p in Path(path).glob('*.json') for r in [json.loads(p.read_text())]}


def request(endpoint,system,user,tokens):
    import requests
    payload={'model':'qwen35_2b_base','messages':[{'role':'system','content':system},{'role':'user','content':user}],
             'temperature':0,'max_tokens':tokens,'chat_template_kwargs':{'enable_thinking':False}}
    for attempt in range(5):
        try:
            start=time.perf_counter(); response=requests.post(endpoint,json=payload,timeout=900); response.raise_for_status()
            result=response.json();choice=result['choices'][0]
            return choice['message']['content'].strip(),{'finish_reason':choice.get('finish_reason'),'usage':result.get('usage',{}),'latency_seconds':time.perf_counter()-start}
        except requests.RequestException:
            if attempt==4:raise
            time.sleep(2**attempt)


def parse_text(raw):
    fields={}
    for name in ['answer','evidence','reference']:
        pattern=r'(?:^|\n)\s*(?:#+\s*)?'+name+r'\s*:\s*(.*?)(?=\n\s*(?:#+\s*)?(?:answer|evidence|reference)\s*:|\Z)'
        found=re.search(pattern,raw,re.I|re.S);fields[name]=found.group(1).strip() if found else ''
    return fields


def generate(args):
    visual=load(ROOT/'experiments/b116_simple_preserving_solver/full/q35/records')
    retrieval={}
    for source in (ROOT/'experiments/b109_visdom_b47_generic_2271/retrieval').glob('*/retrieval.jsonl'):
        for line in source.open():
            row=json.loads(line); retrieval[row['id']]=row['chunks']
    assert len(retrieval)==2271
    ids=sorted(r['id'] for r in json.loads((PILOT/'MANIFEST.json').read_text()))
    ids=[q for i,q in enumerate(ids) if i%args.num_shards==args.shard_index]
    output=EXP/('pilot/'+args.arm+'/records');output.mkdir(parents=True,exist_ok=True)
    for i,q in enumerate(ids,1):
        dest=output/(hashlib.sha256(q.encode()).hexdigest()+'.json')
        if dest.exists():continue
        v=visual[q]
        context='\n\n'.join('Document {}, chunk-{}, rank {}:\n{}'.format(c['document'],c['rank_in_document'],c['rank'],c['text']) for c in retrieval[q])
        text_input='Question:\n{}\n\nRetrieved chunks:\n{}'.format(v['question'],context)
        text_raw,text_meta=request(args.endpoint,TEXT_SYSTEM,text_input,512)
        parsed=parse_text(text_raw)
        solve_input='Original question:\n{}\n\nVisual answer draft:\n{}\n\nGrounded visual evidence:\n{}\n\nSupplementary textual answer and evidence:\n{}'.format(v['question'],v['direct_answer_draft'],v['evidence'],text_raw)
        solve,solve_meta=request(args.endpoint,SOLVE_SYSTEM,solve_input,192)
        found=re.search(r'final_answer\s*:\s*(.*)',solve,re.I|re.S);answer=found.group(1).strip() if found else solve
        if answer.startswith('[') and answer.endswith(']'):answer=answer[1:-1].strip()
        row={'id':q,'question':v['question'],'dataset':v['dataset'],'answer':answer,'baseline_b116_answer':v['answer'],'direct_answer_draft':v['direct_answer_draft'],
             'visual_evidence':v['evidence'],'text_raw':text_raw,'textual_response':parsed,'solve_response':solve,
             'generation':{'text':text_meta,'solve':solve_meta},'arm':args.arm,'reference_used_by_generation':False,
             'model_checkpoint':'optimized_q35_b47_raw' if args.arm=='b47_fusion' else 'base_qwen35_2b',
             'framework':'B116 original direct draft and visual grounding + original-question BM25 compact answer-first text reader + preserving solve',
             'token_limits':{'text':512,'solve':192}}
        tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n');tmp.replace(dest)
        print(json.dumps({'arm':args.arm,'done':i,'total':len(ids),'id':q}),flush=True)


def report():
    baseline=load(ROOT/'experiments/b116_simple_preserving_solver/full/q35/judgments','question_id')
    visdom=load(ROOT/'experiments/b109_visdom_b47_generic_2271/evaluation/judgments/q35','question_id')
    ids={r['id'] for r in json.loads((PILOT/'MANIFEST.json').read_text())}
    groups={n:{q for q in ids if bool(baseline[q]['judge']['correct'])==b and bool(visdom[q]['judge']['correct'])==v} for n,b,v in [('b116_only',True,False),('visdom_only',False,True),('both',True,True),('neither',False,False)]}
    result={'n':200,'group_sizes':{n:len(q) for n,q in groups.items()},'arms':{}}
    for arm,j in [('b116',baseline),('visdom_b47',visdom)]+[(a,load(EXP/('pilot/'+a+'/judgments'),'question_id')) for a in ['base_fusion','b47_fusion']]:
        assert ids<=set(j),(arm,len(j))
        scores={}
        for k in ['correct','factually_correct','complete']:
            count=sum(j[q]['judge'][k] for q in ids);repair=sum(j[q]['judge'][k] and not baseline[q]['judge'][k] for q in ids);harm=sum(baseline[q]['judge'][k] and not j[q]['judge'][k] for q in ids)
            scores[k]={'count':count,'percent':100*count/len(ids),'repairs':repair,'harms':harm,'net':repair-harm}
        data={'scores':scores,'group_correct':{n:sum(j[q]['judge']['correct'] for q in members) for n,members in groups.items()}}
        if arm in ['base_fusion','b47_fusion']:
            records=load(EXP/('pilot/'+arm+'/records'))
            data['text_truncated']=sum(records[q]['generation']['text']['finish_reason']=='length' for q in ids)
            data['text_answer_present']=sum(bool(records[q]['textual_response']['answer']) for q in ids)
            data['text_tokens_mean']=sum(records[q]['generation']['text']['usage'].get('completion_tokens',0) for q in ids)/len(ids)
        result['arms'][arm]=data
    (EXP/'pilot/RESULTS.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['generate','report']);p.add_argument('--arm',choices=['base_fusion','b47_fusion']);p.add_argument('--endpoint');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=4)
    a=p.parse_args()
    if a.action=='report':report()
    else:generate(a)
