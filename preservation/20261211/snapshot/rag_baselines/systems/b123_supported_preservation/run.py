#!/usr/bin/env python3
"""Matched two-family pilot: preserve supported content, not unsupported draft items."""
import argparse
import concurrent.futures
import hashlib
import json
import re
from pathlib import Path

from systems.b121_b116_component_matrix.run import post
from systems.b120_compact_text.run import TEXT_SYSTEM

ROOT=Path(__file__).resolve().parents[2]
EXP=ROOT/'experiments/b123_supported_preservation'
SOLVER='''You are the final answer editor for document question answering.
You receive the question, a direct visual draft, grounded visual evidence, and optional
retrieved textual evidence and its source passages. Preserve supported draft content.
Check every requested entity, condition, comparison, and answer item. Correct a draft fact
only when the supplied evidence explicitly supports the replacement for the same entity,
field, and condition. Do not assume that either the draft or a grounding note is infallible.
Prefer precise visual evidence with explicit row/column, panel, label, or spatial bindings.
Text may fill missing requested facts or correct an unsupported draft claim when its source
passage explicitly supports the same entity and condition and no precise visual binding
contradicts it. A confident note or text answer alone is not proof of a binding.
For lists, retain all supported requested items and remove items that explicitly fail the
question's condition; do not remove an item merely because a partial note omits it.
For comparisons or calculations, include every requested candidate, operand, value, and unit.
Ignore irrelevant text and not-found statements. If a conflict is unresolved, preserve the
draft's relevant content rather than guessing a replacement. Keep necessary explanations
and all requested parts. Do not show analysis or use square brackets.
Return exactly one line: final_answer: <complete answer>'''

def load(path,key='id'):
    return {r[key]:r for p in path.glob('*.json') for r in [json.loads(p.read_text())]}

def atomic(p,row):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp');t.write_text(json.dumps(row,indent=2,ensure_ascii=False)+'\n');t.replace(p)

def prepare():
    manifest=json.loads((ROOT/'experiments/b117_preserving_text/pilot/MANIFEST.json').read_text())
    ids={r['id'] for r in manifest}
    source=[json.loads(l) for l in (ROOT/'experiments/b104_visdom_reader_2271/data/full2271_diagnostic.jsonl').open()]
    (EXP/'data').mkdir(parents=True,exist_ok=True)
    (EXP/'data/diagnostic.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in source if r['question_id'] in ids))
    retrieval={}
    for p in (ROOT/'experiments/b109_visdom_b47_generic_2271/retrieval').glob('*/retrieval.jsonl'):
        for l in p.open():
            r=json.loads(l);retrieval[r['id']]=r['chunks']
    for family in ['q3','q35']:
        baseline=load(ROOT/('experiments/b121_b116_component_matrix/evaluation/'+family+'_direct_base_b82_base/records'))
        rows=[]
        for q in sorted(ids):
            r=baseline[q]
            rows.append({k:r[k] for k in ['id','dataset','question','direct_answer_draft','evidence','answer']})
            rows[-1]['chunks']=retrieval[q]
        (EXP/('data/'+family+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    atomic(EXP/'MANIFEST.json',{'n':len(ids),'families':['q3','q35'],'arms':['visual_control','text_supplement'],
        'direct':'base','search_locate_ground':'cached original base B82; unchanged',
        'text_retrieval':'cached original-question BM25 top-five; same chunks both families',
        'text_tokens':512,'solver_tokens':192,'thinking':False,'adapters':False,
        'comparison':'q3 VisDoM base; q35 VisDoM B47 (best full-benchmark recorded VisDoM per family)',
        'panel':'existing 200-question development panel; not an untouched test',
        'generation_uses_reference':False,'solver_sha256':hashlib.sha256(SOLVER.encode()).hexdigest()})
    (EXP/'PROMPT.txt').write_text(SOLVER+'\n')

def generate(a):
    rows=[json.loads(l) for l in (EXP/('data/'+a.family+'.jsonl')).open()]
    rows=[r for i,r in enumerate(rows) if i%a.num_shards==a.shard_index]
    def request(system,user,tokens):
        result=post(a.endpoint,{'model':'solver','messages':[{'role':'system','content':system},{'role':'user','content':user}],
            'temperature':0,'max_tokens':tokens,'chat_template_kwargs':{'enable_thinking':False}})
        c=result['choices'][0]
        return c['message']['content'].strip(),{'finish_reason':c.get('finish_reason'),'usage':result.get('usage',{})}
    def one(r):
        q=r['id'];stem=hashlib.sha256(q.encode()).hexdigest()+'.json'
        passages='\n\n'.join('Document {}, chunk-{}, rank {}:\n{}'.format(c['document'],c['rank_in_document'],c['rank'],c['text']) for c in r['chunks'])
        scope='pilot' if a.solver_tokens==192 else 'pilot_solver'+str(a.solver_tokens)
        arms=['visual_control','text_supplement']
        if a.solver_tokens!=192:arms=['original_visual']+arms
        for arm in arms:
            dest=EXP/(scope+'/'+a.family+'/'+arm+'/records')/stem
            if dest.exists():continue
            text='No textual evidence supplied.';tm=None
            if arm=='text_supplement':
                textpath=EXP/('pilot/'+a.family+'/text/records')/stem
                if textpath.exists():tr=json.loads(textpath.read_text());text=tr['raw'];tm=tr['generation']
                else:
                    text,tm=request(TEXT_SYSTEM,'Question:\n'+r['question']+'\n\nRetrieved source passages:\n'+passages,512)
                    atomic(textpath,{'id':q,'raw':text,'generation':tm,'reference_used_by_generation':False})
                text+='\n\nRetrieved source passages (verify claims against these):\n'+passages
            user='Original question:\n{}\n\nDirect visual draft:\n{}\n\nGrounded visual evidence:\n{}\n\nOptional textual evidence:\n{}'.format(r['question'],r['direct_answer_draft'],r['evidence'],text)
            system=SOLVER
            if arm=='original_visual':
                system=(ROOT/'experiments/b121_b116_component_matrix/PROMPT.txt').read_text()
                user='Original question:\n{}\n\nDirect visual answer draft:\n{}\n\nGrounded evidence note:\n{}'.format(r['question'],r['direct_answer_draft'],r['evidence'])
            raw,gm=request(system,user,a.solver_tokens)
            found=re.search(r'final_answer\s*:\s*(.*)',raw,re.I|re.S)
            answer=(found.group(1) if found else raw).strip()
            atomic(dest,{'id':q,'dataset':r['dataset'],'question':r['question'],'answer':answer,'solve_response':raw,
                'direct_answer_draft':r['direct_answer_draft'],'evidence':r['evidence'],'baseline_b116_answer':r['answer'],
                'arm':arm,'family':a.family,'direct_checkpoint_kind':'base','b82_checkpoint_kind':'base',
                'grounding_changed':False,'reference_used_by_generation':False,'solver_tokens':a.solver_tokens,
                'generation':{'text':tm,'solve':gm}})
        return q
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for i,q in enumerate(pool.map(one,rows),1):print(json.dumps({'done':i,'total':len(rows),'family':a.family,'id':q}),flush=True)

def report(a):
    ids={r['question_id'] for l in (EXP/'data/diagnostic.jsonl').open() for r in [json.loads(l)]}
    scope='pilot' if a.solver_tokens==192 else 'pilot_solver'+str(a.solver_tokens)
    out={'n':len(ids),'scope':'development pilot','solver_tokens':a.solver_tokens,'families':{}}
    for family in ['q3','q35']:
        base=load(ROOT/('experiments/b121_b116_component_matrix/evaluation/'+family+'_direct_base_b82_base/judgments'),'question_id')
        vp='experiments/b106_visdom_generic_prompt_2271' if family=='q3' else 'experiments/b109_visdom_b47_generic_2271'
        systems={'b116':base,'best_recorded_visdom':load(ROOT/(vp+'/evaluation/judgments/'+family),'question_id')}
        arms=['visual_control','text_supplement'] if a.solver_tokens==192 else ['original_visual','visual_control','text_supplement']
        systems.update({arm:load(EXP/(scope+'/'+family+'/'+arm+'/judgments'),'question_id') for arm in arms})
        out['families'][family]={}
        for arm,j in systems.items():
            assert ids<=set(j),(family,arm,len(j))
            scores={k:{'count':sum(bool(j[q]['judge'][k]) for q in ids),'percent':100*sum(bool(j[q]['judge'][k]) for q in ids)/len(ids)} for k in ['correct','factually_correct','complete']}
            scores['strict_repairs_vs_b116']=sum(j[q]['judge']['correct'] and not base[q]['judge']['correct'] for q in ids)
            scores['strict_harms_vs_b116']=sum(base[q]['judge']['correct'] and not j[q]['judge']['correct'] for q in ids)
            if arm in arms:
                rows=list(load(EXP/(scope+'/'+family+'/'+arm+'/records')).values())
                scores['solver_length_finishes']=sum(r['generation']['solve']['finish_reason']=='length' for r in rows)
            out['families'][family][arm]=scores
    stem='RESULTS' if a.solver_tokens==192 else 'RESULTS_solver'+str(a.solver_tokens)
    atomic(EXP/(stem+'.json'),out)
    lines=['# Supported-preservation development pilot','',
        'Matched 200-question development panel. Both families use base direct drafts and unchanged base B82 SEARCH/LOCATE/GROUND. No adapters. Same solver prompt across families; thinking off. Text reader maximum 512 tokens; solver maximum '+str(a.solver_tokens)+' tokens. Baseline scores are cached original B116 and best recorded full-benchmark VisDoM for each family (Qwen3 base reader; Qwen3.5 B47 reader). This panel has been used for development and is not an untouched test.','']
    for family,systems in out['families'].items():
        lines+=['## '+family,'','| System | Strict | Factual | Complete | Repairs / harms vs original B116 | Solver truncations |','|---|---:|---:|---:|---:|---:|']
        for arm,scores in sorted(systems.items(),key=lambda pair:pair[1]['correct']['count']):
            cells=['{:.1f}% ({})'.format(scores[k]['percent'],scores[k]['count']) for k in ['correct','factually_correct','complete']]
            lines.append('| '+arm+' | '+' | '.join(cells)+' | '+str(scores['strict_repairs_vs_b116'])+' / '+str(scores['strict_harms_vs_b116'])+' | '+str(scores.get('solver_length_finishes','—'))+' |')
        lines+=['']
    (EXP/(stem+'.md')).write_text('\n'.join(lines)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','generate','report']);p.add_argument('--family',choices=['q3','q35']);p.add_argument('--endpoint');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=8);p.add_argument('--solver-tokens',type=int,default=192)
    a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='generate':generate(a)
    else:report(a)
