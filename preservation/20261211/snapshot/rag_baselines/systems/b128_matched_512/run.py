#!/usr/bin/env python3
"""Matched 512-token B47-draft B116 variants and B108 base/B47 references."""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
import re
import time
from pathlib import Path
from collections import Counter
from systems.b126_b116_text_supplement.run import ROOT, BASE_SYSTEM, SOLVER, MODELS, post, atomic, load, metrics
from systems.b127_draft_aware_text_supplement.run import TEXT_SYSTEM as DRAFT_TEXT_SYSTEM
from systems.b105_prompt_b82_vt.run_shared_search import TEXT_SYSTEM, VISUAL_PRIORITY_SYSTEM
from systems.b105_prompt_b82_vt.rerun_visual_priority_solve import SYSTEM as Q3_SOLVE

EXP=ROOT/'experiments/b128_matched_512'
B47={'q3':str(ROOT/'eval_packets/b40_b47_b79_b80_frontier_eval_20261020/models_deploy/b47'),
     'q35':str(ROOT/'training_packets/qwen35_b40_b47_optimized_20261022/outputs/delta16_base/b47/raw_merged')}
ARMS=['b47draft_visual512','b47draft_text512','b47draft_aware512','b108_base512','b108_b47512']
NAMES={'b47draft_visual512':'B116 visual-only: B47 draft + base B82',
       'b47draft_text512':'B116 + text: B47 draft + base B82',
       'b47draft_aware512':'B116 + draft-aware text: B47 draft + base B82',
       'b108_base512':'B108','b108_b47512':'B108 all-B47'}

def prepare():
    (EXP/'data').mkdir(parents=True,exist_ok=True);(EXP/'logs').mkdir(exist_ok=True)
    for f in MODELS:
        source=[json.loads(l) for l in (ROOT/('experiments/b126_b116_text_supplement/data/'+f+'.jsonl')).open()]
        direct={r['id']:r for l in (ROOT/('experiments/b121_b116_component_matrix/data/'+f+'_trained.jsonl')).open() for r in [json.loads(l)]}
        text=load(ROOT/('experiments/b126_b116_text_supplement/evaluation/'+f+'/text512/records'))
        all47=load(ROOT/('experiments/b125_b108_all_b47/evaluation/'+f+'/records'))
        assert len(source)==len(direct)==len(text)==len(all47)==2271
        data=[];trained=[]
        for r in source:
            q=r['id'];d=direct[q];t=text[q];assert r['question']==d['question']==all47[q]['question']==t['question']
            context='\n\n'.join('Rank {}, document {}, chunk-{}:\n{}'.format(c['rank'],c['document'],c['rank_in_document'],c['text']) for c in r['retrieved_chunks'])
            assert t['source_chunks_sha256']==hashlib.sha256(context.encode()).hexdigest()
            data.append({**r,'b47_draft':d['direct_b47'],'source_b47_draft':d['source_direct_b47'],
                'text512':t['text_evidence'],'source_text512':str(ROOT/('experiments/b126_b116_text_supplement/evaluation/'+f+'/text512/records'))})
            trained.append({k:all47[q][k] for k in ['id','dataset','question','direct_answer_draft','search','visual_evidence','visual_page_ids','retrieved_chunks']})
        for profile,rows in [('base',data),('b47',trained)]:
            (EXP/('data/'+f+'_'+profile+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    atomic(EXP/'MANIFEST.json',{'questions_per_family':2271,'families':list(MODELS),'base_checkpoints':MODELS,'b47_checkpoints':B47,
        'arms':NAMES,'text_tokens':512,'solver_tokens':512,'thinking':False,'reference_used_by_generation':False,
        'b116_roles':'Only the direct draft uses B47; SEARCH/LOCATE/visual GROUND/text GROUND/final SOLVE use base',
        'b108_roles':'base512 uses base in every role; b47512 uses B47 in every role',
        'upstream':'Frozen cached drafts, SEARCH/LOCATE/visual grounding and BM25 chunks; direct draft budget 256 and visual-ground budget 320 remain unchanged',
        'cache_reuse':'Base ordinary text512 from B126 is draft-independent; B47-conditioned draft-aware text512 and all-B47 ordinary text512 are regenerated',
        'unchanged_visdom':'VisDoM remains a released-budget reference; no relabeling of historical metrics'})
    for name,prompt in [('VISUAL_SOLVER',BASE_SYSTEM),('SUPPLEMENT_SOLVER',SOLVER),('DRAFT_TEXT',DRAFT_TEXT_SYSTEM),('ORDINARY_TEXT',TEXT_SYSTEM)]:
        (EXP/(name+'_PROMPT.txt')).write_text(prompt+'\n')

def generate(a):
    rows=[json.loads(l) for l in (EXP/('data/'+a.family+'_'+a.profile+'.jsonl')).open()]
    rows=[r for i,r in enumerate(rows) if i%a.num_shards==a.shard_index]
    def request(system,user):
        start=time.perf_counter();v=post(a.endpoint,{'model':'runner','messages':[{'role':'system','content':system},{'role':'user','content':user}],
            'temperature':0,'max_tokens':512,'chat_template_kwargs':{'enable_thinking':False}})
        c=v['choices'][0]
        return c['message']['content'].strip(),{'finish_reason':c.get('finish_reason'),'usage':v.get('usage',{}),'latency_seconds':time.perf_counter()-start}
    def one(r):
        q=r['id'];stem=hashlib.sha256(q.encode()).hexdigest()+'.json'
        arms=ARMS[:4] if a.profile=='base' else ARMS[4:]
        for arm in arms:
            dest=EXP/('evaluation/'+a.family+'/'+arm+'/records')/stem
            if dest.exists():continue
            draft=r['b47_draft'] if arm.startswith('b47draft') else r['direct_answer_draft']
            visual=r['visual_evidence'];text='';tm=None
            if arm=='b47draft_text512' or arm=='b108_base512':text=r['text512']
            elif arm in ['b47draft_aware512','b108_b47512']:
                tp=EXP/('evaluation/'+a.family+'/'+arm+'/text_records')/stem
                if tp.exists():tr=json.loads(tp.read_text());text=tr['text_evidence'];tm=tr['generation']
                else:
                    context='\n\n'.join('Rank {}, document {}, chunk-{}:\n{}'.format(c['rank'],c['document'],c['rank_in_document'],c['text']) for c in r['retrieved_chunks'])
                    if arm=='b47draft_aware512':
                        user='Original question:\n{}\n\nDirect visual answer draft:\n{}\n\nRetrieved chunks:\n{}'.format(r['question'],draft,context);ts=DRAFT_TEXT_SYSTEM
                    else:
                        user='Original question:\n{}\n\nEvidence request generated by B82 SEARCH:\n{}\n\nRetrieved chunks:\n{}'.format(r['question'],r['search'],context);ts=TEXT_SYSTEM
                    text,tm=request(ts,user)
                    atomic(tp,{'id':q,'text_evidence':text,'generation':tm,'reference_used_by_generation':False,'text_tokens':512})
            if arm.startswith('b108'):
                if a.family=='q3':
                    t=text
                    if re.search(r'evidence:\s*(?:\[\s*)?not found',t,re.I):t='DISCARDED: the textual route returned `not found`.'
                    user='Question:\n{}\n\nDirect answer draft (untrusted):\n{}\n\nPRIMARY visual evidence from selected pages {}:\n{}\n\nSUPPLEMENTARY textual evidence:\n{}'.format(r['question'],draft,r['visual_page_ids'],visual,t);system=Q3_SOLVE
                else:
                    user='Question:\n{}\n\nDirect answer draft (untrusted):\n{}\n\nVisual evidence from selected pages {}:\n{}\n\nTextual evidence retrieved with the same B82 SEARCH request:\n{}'.format(r['question'],draft,r['visual_page_ids'],visual,text);system=VISUAL_PRIORITY_SYSTEM
            else:
                user='Original question:\n{}\n\nDirect visual answer draft:\n{}\n\nGrounded evidence note:\n{}'.format(r['question'],draft,visual)
                system=BASE_SYSTEM if arm=='b47draft_visual512' else SOLVER
                if arm!='b47draft_visual512':user+='\n\nSupplementary textual evidence (missing requested items only):\n'+text
            raw,gm=request(system,user)
            found=re.search(r'final_answer\s*:\s*(.*)',raw,re.I|re.S);answer=(found.group(1) if found else raw).strip()
            if answer.startswith('[') and answer.endswith(']'):answer=answer[1:-1].strip()
            atomic(dest,{'id':q,'dataset':r['dataset'],'question':r['question'],'answer':answer,'arm':arm,'solve_response':raw,
                'family':a.family,'profile':a.profile,'direct_answer_draft':draft,'visual_evidence':visual,'text_evidence':text,
                'checkpoint':MODELS[a.family] if a.profile=='base' else B47[a.family],
                'draft_checkpoint':B47[a.family] if arm.startswith('b47draft') or a.profile=='b47' else MODELS[a.family],
                'generation':{'text':tm,'solve':gm},'text_tokens':512 if text else None,'solver_tokens':512,
                'source_b47_draft':r.get('source_b47_draft'),'reference_used_by_generation':False})
        return q
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i,q in enumerate(pool.map(one,rows),1):print(json.dumps({'done':i,'total':len(rows),'id':q,'family':a.family,'profile':a.profile}),flush=True)

def report():
    out={'questions':2271,'status':'complete','families':{}}
    old={r.get('id',r.get('question_id')) for l in (ROOT/'experiments/b82_modular_agent/data/complete1514.jsonl').open() for r in [json.loads(l)]}
    lines=['# Matched text-512 / solver-512 comparisons','',
        'Full 2,271-question benchmark, Qwen3-VL-2B and Qwen3.5-2B. B116 variants use B47 only for the direct draft, with base B82 evidence and base final solvers. B108 is evaluated with all-base and all-B47 checkpoints. Textual grounding and final solver caps are 512 throughout these new variants; thinking off. Cached upstream visual stages are fixed. Frozen Qwen3.5-27B judge; no reference answers enter generation.','']
    baselines={'b47draft_visual512':('experiments/b126_b116_text_supplement/evaluation','visual_only_512/judgments'),
               'b47draft_text512':('experiments/b126_b116_text_supplement/evaluation','regenerated_text512/judgments'),
               'b47draft_aware512':('experiments/b127_draft_aware_text_supplement/evaluation','judgments')}
    for f in MODELS:
        out['families'][f]={};lines+=['## '+f,'','| System | Strict | Factual | Complete | Average |','|---|---:|---:|---:|---:|']
        for arm in ARMS:
            p=load(EXP/('evaluation/'+f+'/'+arm+'/records'));j=load(EXP/('evaluation/'+f+'/'+arm+'/judgments'),'question_id')
            assert len(p)==len(j)==2271 and set(p)==set(j),(f,arm,len(p),len(j))
            s=metrics(j.values());s['scopes']={'original1514':metrics(r for q,r in j.items() if q in old),'new757':metrics(r for q,r in j.items() if q not in old)}
            s['by_dataset']={d:metrics(r for r in j.values() if r['dataset']==d) for d in sorted({r['dataset'] for r in j.values()})}
            s['solver_finish_reasons']=dict(Counter(r['generation']['solve']['finish_reason'] for r in p.values()))
            if arm in baselines:
                prefix,suffix=baselines[arm];other=load(ROOT/prefix/f/suffix,'question_id');assert set(other)==set(j)
                s['base_draft_counterpart']=metrics(other.values())
                s['vs_base_draft']={k:{'repairs':sum(j[q]['judge'][k] and not other[q]['judge'][k] for q in j),'harms':sum(other[q]['judge'][k] and not j[q]['judge'][k] for q in j)} for k in ['correct','factually_correct','complete']}
            out['families'][f][arm]=s
        for arm,s in sorted(out['families'][f].items(),key=lambda pair:pair[1]['average']):
            lines.append('| '+NAMES[arm]+' | '+' | '.join('{:.2f}% ({})'.format(s[k]['percent'],s[k]['count']) for k in ['correct','factually_correct','complete'])+' | {:.2f}% |'.format(s['average']))
        lines+=['']
    atomic(EXP/'RESULTS.json',out);(EXP/'RESULTS.md').write_text('\n'.join(lines)+'\n');print(json.dumps(out,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','generate','report']);p.add_argument('--family',choices=list(MODELS));p.add_argument('--profile',choices=['base','b47']);p.add_argument('--endpoint');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=48);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='generate':generate(a)
    else:report()
