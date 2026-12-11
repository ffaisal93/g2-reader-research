#!/usr/bin/env python3
"""Visual-priority grounding with optional textual supplements; matched control."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
EXP=ROOT/'experiments/b122_text_guided_ground'
PILOT=ROOT/'experiments/b117_preserving_text/pilot'
GROUND_SYSTEM='''Read the selected page images and extract the facts needed by the original
question. A visual answer draft and optional retrieved textual passages are supplied as context.
Visible image evidence has priority. Preserve entity names, years, values, units, conditions,
comparison candidates, and table row/column or figure/panel bindings. Use textual claims as
hints about what to inspect, not as proof of what an image says. If a textual claim conflicts
with a visible image fact, report the visible fact and flag the textual conflict. Text may
supplement facts missing from the images when the supplied passage explicitly supports the
same entity and condition; label such facts as text-only. Do not reject a relevant prose fact
merely because its passage is outside the selected images. If a binding cannot be verified,
report the uncertainty instead of guessing. The direct draft may use other retrieved pages;
absence from this selected subset does not prove that draft wrong. Do not produce a final
answer or long reasoning. Include all facts or operands needed for the requested answer.
Return concise evidence with visual facts and textual supplements clearly distinguished,
then references to image identifiers or document/chunk identifiers. Flag unresolved conflicts.
evidence: supported facts, with visual/text source labels and conditions
reference: supporting image or document/chunk identifiers'''


def load(path,key='id'):
    return {r[key]:r for p in Path(path).glob('*.json') for r in [json.loads(p.read_text())]}


def post(endpoint,system,content,tokens):
    import requests
    payload={'model':'qwen35_2b_base','messages':[{'role':'system','content':system},{'role':'user','content':content}],
        'temperature':0,'max_tokens':tokens,'chat_template_kwargs':{'enable_thinking':False}}
    for attempt in range(5):
        try:
            start=time.perf_counter();response=requests.post(endpoint,json=payload,timeout=900);response.raise_for_status()
            value=response.json();choice=value['choices'][0]
            return choice['message']['content'].strip(),{'finish_reason':choice.get('finish_reason'),'usage':value.get('usage',{}),'latency_seconds':time.perf_counter()-start}
        except requests.RequestException:
            if attempt==4:raise
            time.sleep(2**attempt)


def generate(args):
    from systems.b82_modular_agent.run_modular_eval import visual_content
    visual=load(ROOT/'experiments/b116_simple_preserving_solver/full/q35/records')
    text=load(ROOT/'experiments/b120_compact_text/pilot/base_fusion/records')
    data={r['question_id']:r for line in (ROOT/'experiments/b104_visdom_reader_2271/data/full2271_diagnostic.jsonl').open() for r in [json.loads(line)]}
    retrieval={}
    for path in (ROOT/'experiments/b109_visdom_b47_generic_2271/retrieval').glob('*/retrieval.jsonl'):
        for line in path.open():
            r=json.loads(line);retrieval[r['id']]=r['chunks']
    ids=sorted(r['id'] for r in json.loads((PILOT/'MANIFEST.json').read_text()))
    ids=[q for i,q in enumerate(ids) if i%args.num_shards==args.shard_index]
    system=(ROOT/'experiments/b121_b116_component_matrix/PROMPT.txt').read_text()
    out=EXP/('pilot/'+args.arm+'/records');out.mkdir(parents=True,exist_ok=True)
    for i,q in enumerate(ids,1):
        path=out/(hashlib.sha256(q.encode()).hexdigest()+'.json')
        if path.exists():continue
        v=visual[q];wanted=set(v['predicted_page_ids']);pages=[p for p in data[q]['candidate_pages'] if p['id'] in wanted]
        assert pages,(q,wanted)
        context='No textual passages supplied for this visual-only control.'
        if args.arm=='text_guided':
            passages='\n\n'.join('Document {}, chunk-{}, rank {}:\n{}'.format(c['document'],c['rank_in_document'],c['rank'],c['text']) for c in retrieval[q])
            context='Candidate textual answer/evidence (must be checked against its sources):\n{}\n\nActual retrieved source passages:\n{}'.format(text[q]['text_raw'],passages)
        tail='Original question:\n{}\n\nDirect visual answer draft:\n{}\n\nOptional textual context:\n{}'.format(v['question'],v['direct_answer_draft'],context)
        ground,gm=post(args.endpoint,GROUND_SYSTEM,visual_content(pages,tail,1003520),320)
        prompt='Original question:\n{}\n\nDirect visual answer draft:\n{}\n\nGrounded evidence note:\n{}'.format(v['question'],v['direct_answer_draft'],ground)
        raw,sm=post(args.endpoint,system,prompt,192)
        found=re.search(r'final_answer\s*:\s*(.*)',raw,re.I|re.S);answer=found.group(1).strip() if found else raw
        if answer.startswith('[') and answer.endswith(']'):answer=answer[1:-1].strip()
        row={'id':q,'dataset':v['dataset'],'question':v['question'],'answer':answer,'arm':args.arm,
            'direct_answer_draft':v['direct_answer_draft'],'baseline_b116_answer':v['answer'],
            'selected_pages':pages,'grounded_evidence':ground,'solve_response':raw,
            'text_context_supplied':args.arm=='text_guided','visual_priority':True,
            'reference_used_by_generation':False,'checkpoint':'base_qwen35_2b',
            'generation':{'ground':gm,'solve':sm},'token_limits':{'text_reader':512,'ground':320,'solve':192},
            'ground_prompt_sha256':hashlib.sha256(GROUND_SYSTEM.encode()).hexdigest(),
            'solver_prompt_sha256':hashlib.sha256(system.encode()).hexdigest()}
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
        print(json.dumps({'arm':args.arm,'done':i,'total':len(ids),'id':q}),flush=True)


def report():
    base=load(ROOT/'experiments/b116_simple_preserving_solver/full/q35/judgments','question_id')
    vis=load(ROOT/'experiments/b109_visdom_b47_generic_2271/evaluation/judgments/q35','question_id')
    ids={r['id'] for r in json.loads((PILOT/'MANIFEST.json').read_text())}
    groups={n:{q for q in ids if bool(base[q]['judge']['correct'])==b and bool(vis[q]['judge']['correct'])==v} for n,b,v in [('b116_only',True,False),('visdom_only',False,True),('both',True,True),('neither',False,False)]}
    result={'n':len(ids),'group_sizes':{n:len(q) for n,q in groups.items()},'arms':{}}
    for arm,j in [('b116',base),('visdom_b47',vis)]+[(a,load(EXP/('pilot/'+a+'/judgments'),'question_id')) for a in ['visual_control','text_guided']]:
        assert ids<=set(j),(arm,len(j));s={}
        for k in ['correct','factually_correct','complete']:
            count=sum(j[q]['judge'][k] for q in ids);repair=sum(j[q]['judge'][k] and not base[q]['judge'][k] for q in ids);harm=sum(base[q]['judge'][k] and not j[q]['judge'][k] for q in ids)
            s[k]={'count':count,'percent':100*count/len(ids),'repairs':repair,'harms':harm,'net':repair-harm}
        result['arms'][arm]={'scores':s,'group_correct':{n:sum(j[q]['judge']['correct'] for q in qq) for n,qq in groups.items()}}
    (EXP/'pilot/RESULTS.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['generate','report']);p.add_argument('--arm',choices=['visual_control','text_guided']);p.add_argument('--endpoint');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=4)
    a=p.parse_args()
    if a.action=='report':report()
    else:generate(a)
