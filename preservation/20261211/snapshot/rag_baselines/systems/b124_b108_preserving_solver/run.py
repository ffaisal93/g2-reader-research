#!/usr/bin/env python3
"""Only replace B108's solver; preserve its exact cached upstream inputs."""
import argparse
import concurrent.futures
import hashlib
import json
import re
from pathlib import Path

from systems.b121_b116_component_matrix.run import post
from systems.b105_prompt_b82_vt.rerun_visual_priority_solve import SYSTEM as ORIGINAL
from systems.b105_prompt_b82_vt.run_shared_search import VISUAL_PRIORITY_SYSTEM as ORIGINAL_Q35

ROOT=Path(__file__).resolve().parents[2]
EXP=ROOT/'experiments/b124_b108_preserving_solver'
PRESERVING='''You are the final answer editor for document question answering.
You receive the original question, a direct visual answer draft, grounded visual evidence,
and supplementary textual evidence. Use the direct draft as the default. Correct it only
when evidence explicitly identifies the contradicting entity, value, row, column, or statement.
Prefer precise visual evidence for table cells, chart values, labels, row/column bindings,
layout, and spatial relations. Text may fill missing requested facts when it explicitly
supports the same entity, field, and condition and does not conflict with precise visual
evidence. Ignore irrelevant text, unsupported interpretations, and not-found statements.
Do not replace a complete draft with a shorter answer. Answer every requested part and
retain necessary entities, values, units, comparisons, and explanations. For how/why
questions, return a complete explanatory sentence. If the evidence is incomplete, ambiguous,
or conflicts without an explicit binding, preserve the direct draft. Do not show analysis
and do not use square brackets.
Return exactly one line beginning with:
final_answer: <complete answer>'''

def load(p,key='id'):
    return {r[key]:r for f in p.glob('*.json') for r in [json.loads(f.read_text())]}

def atomic(p,r):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp');t.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n');t.replace(p)

def generate(a):
    ids={r['question_id'] for l in (ROOT/'experiments/b123_supported_preservation/data/diagnostic.jsonl').open() for r in [json.loads(l)]}
    source=load(ROOT/('experiments/b108_visual_priority_b82_vt_'+a.family+'_2271/evaluation/records'))
    rows=[source[q] for i,q in enumerate(sorted(ids)) if i%a.num_shards==a.shard_index]
    def one(r):
        text=r['text_evidence']
        if a.family=='q3' and re.search(r'evidence:\s*(?:\[\s*)?not found',text,re.I):text='DISCARDED: the textual route returned `not found`.'
        user='Question:\n{}\n\nDirect answer draft (untrusted):\n{}\n\nPRIMARY visual evidence from selected pages {}:\n{}\n\nSUPPLEMENTARY textual evidence:\n{}'.format(r['question'],r['direct_answer_draft'],r['visual_page_ids'],r['visual_evidence'],text)
        if a.family=='q35':
            user='Question:\n{}\n\nDirect answer draft (untrusted):\n{}\n\nVisual evidence from selected pages {}:\n{}\n\nTextual evidence retrieved with the same B82 SEARCH request:\n{}'.format(r['question'],r['direct_answer_draft'],r['visual_page_ids'],r['visual_evidence'],text)
        for arm,system in [('original',ORIGINAL if a.family=='q3' else ORIGINAL_Q35),('preserving',PRESERVING)]:
            p=EXP/('pilot/'+a.family+'/'+arm+'/records')/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')
            if p.exists():continue
            value=post(a.endpoint,{'model':'solver','messages':[{'role':'system','content':system},{'role':'user','content':user}],
                'temperature':0,'max_tokens':512,'chat_template_kwargs':{'enable_thinking':False}})
            c=value['choices'][0];raw=c['message']['content'].strip();match=re.search(r'final_answer:\s*(.*)',raw,re.I|re.S)
            atomic(p,{'id':r['id'],'dataset':r['dataset'],'question':r['question'],'answer':(match.group(1) if match else raw).strip(),
                'solve_response':raw,'arm':arm,'family':a.family,'source_b108_answer':r['answer'],
                'direct_answer_draft':r['direct_answer_draft'],'visual_evidence':r['visual_evidence'],'text_evidence':r['text_evidence'],
                'source_inputs_sha256':hashlib.sha256(user.encode()).hexdigest(),'solver_prompt_sha256':hashlib.sha256(system.encode()).hexdigest(),
                'reference_used_by_generation':False,'solver_tokens':512,
                'generation':{'finish_reason':c.get('finish_reason'),'usage':value.get('usage',{})}})
        return r['id']
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for i,q in enumerate(pool.map(one,rows),1):print(json.dumps({'done':i,'total':len(rows),'id':q}),flush=True)

def report():
    ids={r['question_id'] for l in (ROOT/'experiments/b123_supported_preservation/data/diagnostic.jsonl').open() for r in [json.loads(l)]}
    out={'n':len(ids),'scope':'development pilot','solver_tokens':512,'only_change':'final solver system prompt','families':{}}
    for f in ['q3','q35']:
        b108=load(ROOT/('experiments/b108_visual_priority_b82_vt_'+f+'_2271/evaluation/judgments'),'question_id')
        vis='b106_visdom_generic_prompt_2271' if f=='q3' else 'b109_visdom_b47_generic_2271'
        systems={'cached_b108_384':b108,'best_recorded_visdom':load(ROOT/('experiments/'+vis+'/evaluation/judgments/'+f),'question_id'),
            'b116_visual_only_512':load(ROOT/('experiments/b123_supported_preservation/pilot_solver512/'+f+'/original_visual/judgments'),'question_id')}
        systems.update({a:load(EXP/('pilot/'+f+'/'+a+'/judgments'),'question_id') for a in ['original','preserving']})
        out['families'][f]={}
        for arm,j in systems.items():
            assert ids<=set(j),(f,arm,len(j))
            out['families'][f][arm]={k:{'count':sum(j[q]['judge'][k] for q in ids),'percent':100*sum(j[q]['judge'][k] for q in ids)/len(ids)} for k in ['correct','factually_correct','complete']}
            out['families'][f][arm]['average']=sum(out['families'][f][arm][k]['percent'] for k in ['correct','factually_correct','complete'])/3
        o=systems['original'];p=systems['preserving']
        out['families'][f]['preserving_vs_original']={'strict_repairs':sum(p[q]['judge']['correct'] and not o[q]['judge']['correct'] for q in ids),'strict_harms':sum(o[q]['judge']['correct'] and not p[q]['judge']['correct'] for q in ids)}
        records={arm:load(EXP/('pilot/'+f+'/'+arm+'/records')) for arm in ['original','preserving']}
        identical={q for q in ids if records['original'][q]['answer'].strip()==records['preserving'][q]['answer'].strip()}
        out['families'][f]['identical_answer_audit']={'n':len(identical),'strict_judge_disagreements':sum(o[q]['judge']['correct']!=p[q]['judge']['correct'] for q in identical)}
        for arm in ['original','preserving']:
            out['families'][f][arm]['solver_truncations']=sum(r['generation']['finish_reason']=='length' for r in records[arm].values())
    atomic(EXP/'RESULTS.json',out)
    lines=['# B108 final solver swap: matched development pilot','',
        '200 questions per model family. Original B108 direct draft, visual evidence and shared-SEARCH textual evidence are unchanged. Both solver arms use the same inputs and a 512-token output limit. Thinking is off; all inference roles use the base model. Frozen Qwen3.5-27B judges evaluate strict correctness, factual correctness and completeness. These are development-panel results, not untouched-test or full-benchmark scores.','']
    for family,systems in out['families'].items():
        lines+=['## '+family,'','| System | Strict | Factual | Complete | Average |','|---|---:|---:|---:|---:|']
        scores=[(arm,s) for arm,s in systems.items() if 'correct' in s]
        for arm,s in sorted(scores,key=lambda pair:pair[1]['average']):
            lines.append('| '+arm+' | '+' | '.join('{:.1f}% ({})'.format(s[k]['percent'],s[k]['count']) for k in ['correct','factually_correct','complete'])+' | {:.2f}% |'.format(s['average']))
        pair=systems['preserving_vs_original'];audit=systems['identical_answer_audit']
        lines+=['','Preserving versus original solver: '+str(pair['strict_repairs'])+' repairs and '+str(pair['strict_harms'])+' harms. Identical answers: '+str(audit['n'])+'; strict judge disagreements among identical answers: '+str(audit['strict_judge_disagreements'])+'.','']
    (EXP/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['generate','report']);p.add_argument('--family',choices=['q3','q35']);p.add_argument('--endpoint');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=8);p.add_argument('--solver-tokens',type=int,default=512)
    a=p.parse_args()
    if a.action=='generate':generate(a)
    else:report()
