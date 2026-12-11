#!/usr/bin/env python3
"""B108 with the family-specific B47 checkpoint in every LLM role."""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

from systems.b82_modular_agent.build_datasets import PROMPTS
from systems.b82_modular_agent.run_modular_eval import visual_content, parse_page_ids
from systems.b105_prompt_b82_vt.run_shared_search import TEXT_SYSTEM, VISUAL_PRIORITY_SYSTEM
from systems.b105_prompt_b82_vt.rerun_visual_priority_solve import SYSTEM as Q3_SOLVE_SYSTEM
from systems.b121_b116_component_matrix.run import post

ROOT=Path(__file__).resolve().parents[2]
EXP=ROOT/'experiments/b125_b108_all_b47'
CHUNKS=ROOT/'experiments/b109_visdom_b47_generic_2271/retrieval'
MODELS={'q3':ROOT/'eval_packets/b40_b47_b79_b80_frontier_eval_20261020/models_deploy/b47',
        'q35':ROOT/'training_packets/qwen35_b40_b47_optimized_20261022/outputs/delta16_base/b47/raw_merged'}

def atomic(p,r):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp');t.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n');t.replace(p)

def prepare():
    diagnostic=[json.loads(l) for l in (ROOT/'experiments/b104_visdom_reader_2271/data/full2271_diagnostic.jsonl').open()]
    assert len(diagnostic)==2271
    (EXP/'data').mkdir(parents=True,exist_ok=True);(EXP/'logs').mkdir(exist_ok=True)
    for family in MODELS:
        cache={r['id']:r for l in (ROOT/('experiments/b121_b116_component_matrix/data/'+family+'_trained.jsonl')).open() for r in [json.loads(l)]}
        rows=[]
        for d in diagnostic:
            q=d['question_id'];c=cache[q];assert c['question']==d['question']
            assert len(d['candidate_pages'])==5
            rows.append({'id':q,'dataset':d['dataset'],'question':d['question'],'candidate_pages':d['candidate_pages'],
                'direct_answer_draft':c['direct_b47'],'source_direct':c['source_direct_b47']})
        (EXP/('data/'+family+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    atomic(EXP/'MANIFEST.json',{'questions_per_family':2271,'families':{k:str(v) for k,v in MODELS.items()},
        'roles':'direct, SEARCH, LOCATE, visual GROUND, text GROUND, SOLVE all use B47; no B82 adapters',
        'cached_direct':'exact B47 draft from the validated B121 bank; original 256-token prompt',
        'pixels':1003520,'visual_pages':5,'text_chunks':5,'text_retrieval':'original B108 shared SEARCH query, frozen VisDoM BM25 index',
        'tokens':{'direct':256,'search':160,'locate':192,'visual_ground':320,'text_ground':384,'solve':384},
        'thinking':False,'reference_used_by_generation':False,'generic_dataset_independent_prompts':True,
        'prompt_hashes':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in {'search':PROMPTS['search'],'locate':PROMPTS['locate'],'visual_ground':PROMPTS['ground'],'text_ground':TEXT_SYSTEM,'q3_solve':Q3_SOLVE_SYSTEM,'q35_solve':VISUAL_PRIORITY_SYSTEM}.items()}})

class BM25:
    def __init__(self,dataset):
        self.chunks=[json.loads(l) for l in (CHUNKS/dataset/'chunks.jsonl').open()]
        self.postings=defaultdict(list);df=Counter();lengths=[]
        for i,c in enumerate(self.chunks):
            words=c['text'].split();lengths.append(len(words))
            for word,freq in Counter(words).items():self.postings[word].append((i,freq));df[word]+=1
        n=len(self.chunks);self.lengths=np.asarray(lengths,dtype=np.float64);avg=float(self.lengths.mean())
        raw={w:math.log(n-f+0.5)-math.log(f+0.5) for w,f in df.items()};mean=sum(raw.values())/len(raw)
        self.idf={w:v if v>=0 else 0.25*mean for w,v in raw.items()}
        self.norm=1.5*(1-0.75+0.75*self.lengths/avg)
    def retrieve(self,query):
        scores=np.zeros(len(self.chunks),dtype=np.float64)
        for word in query.split():
            for i,freq in self.postings.get(word,()):scores[i]+=self.idf[word]*freq*2.5/(freq+self.norm[i])
        return [{'rank':rank,'score':float(scores[i]),**self.chunks[int(i)]} for rank,i in enumerate(np.argsort(-scores,kind='stable')[:5],1)]

def generate(a):
    rows=[json.loads(l) for l in (EXP/('data/'+a.family+'.jsonl')).open()]
    rows=[r for i,r in enumerate(rows) if i%a.num_shards==a.shard_index]
    indexes={d:BM25(d) for d in {r['dataset'] for r in rows}}
    def request(system,content,tokens):
        start=time.perf_counter();v=post(a.endpoint,{'model':'b47','messages':[{'role':'system','content':system},{'role':'user','content':content}],
            'temperature':0,'max_tokens':tokens,'chat_template_kwargs':{'enable_thinking':False}})
        c=v['choices'][0]
        return c['message']['content'].strip(),{'finish_reason':c.get('finish_reason'),'usage':v.get('usage',{}),'latency_seconds':time.perf_counter()-start,'model':'b47'}
    def one(r):
        stem=hashlib.sha256(r['id'].encode()).hexdigest()+'.json'
        dest=EXP/('evaluation/'+a.family+'/records')/stem
        if dest.exists():return r['id']
        checkpoint=EXP/('evaluation/'+a.family+'/stages')/stem
        state=json.loads(checkpoint.read_text()) if checkpoint.exists() else {'id':r['id'],'generation':{}}
        def stage(name,system,content,tokens):
            if name not in state:
                state[name],state['generation'][name]=request(system,content,tokens);atomic(checkpoint,state)
            return state[name]
        search=stage('search',PROMPTS['search'],'Original question: '+r['question'],160)
        chunks=indexes[r['dataset']].retrieve(search)
        locate=stage('locate',PROMPTS['locate'],visual_content(r['candidate_pages'],'Original question: {}\nEvidence request: {}'.format(r['question'],search),1003520),192)
        selected_ids=parse_page_ids(locate,[p['id'] for p in r['candidate_pages']]) or [p['id'] for p in r['candidate_pages']]
        selected=[p for p in r['candidate_pages'] if p['id'] in selected_ids]
        evidence=stage('visual_evidence',PROMPTS['ground'],visual_content(selected,'Question: '+r['question'],1003520),320)
        context='\n\n'.join('Rank {}, document {}, chunk-{}:\n{}'.format(c['rank'],c['document'],c['rank_in_document'],c['text']) for c in chunks)
        text=stage('text_evidence',TEXT_SYSTEM,'Original question:\n{}\n\nEvidence request generated by B82 SEARCH:\n{}\n\nRetrieved chunks:\n{}'.format(r['question'],search,context),384)
        if a.family=='q3':
            t=text
            if re.search(r'evidence:\s*(?:\[\s*)?not found',t,re.I):t='DISCARDED: the textual route returned `not found`.'
            prompt='Question:\n{}\n\nDirect answer draft (untrusted):\n{}\n\nPRIMARY visual evidence from selected pages {}:\n{}\n\nSUPPLEMENTARY textual evidence:\n{}'.format(r['question'],r['direct_answer_draft'],selected_ids,evidence,t)
            system=Q3_SOLVE_SYSTEM
        else:
            prompt='Question:\n{}\n\nDirect answer draft (untrusted):\n{}\n\nVisual evidence from selected pages {}:\n{}\n\nTextual evidence retrieved with the same B82 SEARCH request:\n{}'.format(r['question'],r['direct_answer_draft'],selected_ids,evidence,text)
            system=VISUAL_PRIORITY_SYSTEM
        raw=stage('solve_response',system,prompt,384)
        matches=re.findall(r'final_answer:\s*(.*)',raw,re.I)
        atomic(dest,{'id':r['id'],'dataset':r['dataset'],'question':r['question'],'answer':matches[-1].strip() if matches else raw,
            'direct_answer_draft':r['direct_answer_draft'],'source_direct':r['source_direct'],'search':search,'locate':locate,
            'visual_page_ids':selected_ids,'visual_evidence':evidence,'text_evidence':text,'retrieved_chunks':chunks,
            'solve_response':raw,'generation':state['generation'],'checkpoint':str(MODELS[a.family]),
            'all_llm_roles':'b47','b82_adapters':False,'reference_used_by_generation':False,
            'framework':'B108 shared SEARCH visual-priority prompt pipeline; every LLM role uses B47'})
        return r['id']
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i,q in enumerate(pool.map(one,rows),1):print(json.dumps({'done':i,'total':len(rows),'id':q,'family':a.family}),flush=True)

def report():
    out={'questions':2271,'status':'complete','families':{}}
    old={json.loads(l).get('id',json.loads(l).get('question_id')) for l in (ROOT/'experiments/b82_modular_agent/data/complete1514.jsonl').open()}
    def metrics(rows):
        rows=list(rows);s={'n':len(rows)}
        for k in ['correct','factually_correct','complete']:
            n=sum(r['judge'][k] for r in rows);s[k]={'count':n,'percent':100*n/len(rows)}
        s['average']=sum(s[k]['percent'] for k in ['correct','factually_correct','complete'])/3
        return s
    for f in MODELS:
        preds={r['id']:r for p in (EXP/('evaluation/'+f+'/records')).glob('*.json') for r in [json.loads(p.read_text())]}
        judges={r['question_id']:r for p in (EXP/('evaluation/'+f+'/judgments')).glob('*.json') for r in [json.loads(p.read_text())]}
        assert len(preds)==len(judges)==2271 and set(preds)==set(judges),(f,len(preds),len(judges))
        scores=metrics(judges.values())
        scores['scopes']={'full2271':metrics(judges.values()),'original1514':metrics(r for q,r in judges.items() if q in old),'new757':metrics(r for q,r in judges.items() if q not in old)}
        scores['by_dataset']={d:metrics(r for r in judges.values() if r['dataset']==d) for d in sorted({r['dataset'] for r in judges.values()})}
        scores['comparisons']={}
        for label,path in [('b108_base',ROOT/('experiments/b108_visual_priority_b82_vt_'+f+'_2271/evaluation/judgments')),
                           ('visdom_b47',ROOT/('experiments/b109_visdom_b47_generic_2271/evaluation/judgments/'+f))]:
            other={r['question_id']:r for p in path.glob('*.json') for r in [json.loads(p.read_text())]}
            assert set(other)==set(judges)
            scores['comparisons'][label]={'scores':metrics(other.values()),'paired':{k:{'repairs':sum(r['judge'][k] and not other[q]['judge'][k] for q,r in judges.items()),'harms':sum(other[q]['judge'][k] and not r['judge'][k] for q,r in judges.items())} for k in ['correct','factually_correct','complete']}}
        scores['generation_finish_reasons']={s:dict(Counter(r['generation'][s]['finish_reason'] for r in preds.values())) for s in ['search','locate','visual_evidence','text_evidence','solve_response']}
        out['families'][f]=scores
    atomic(EXP/'RESULTS.json',out)
    lines=['# B108 using B47 in every LLM role','',
        'Full 2,271-question VisDoMBench, frozen Qwen3.5-27B judge. B47 performs the direct draft, SEARCH, LOCATE, visual GROUND, textual GROUND and final visual-priority SOLVE. No separately trained B82 adapters. Matching cached B47 direct drafts are reused. All other stages are freshly generated. Original B108 prompts, budgets, rendered pages, 1,003,520-pixel cap and shared-SEARCH BM25 retrieval are retained; thinking is off.','']
    for f,s in out['families'].items():
        lines+=['## '+f,'','| System | Strict | Factual | Complete | Average |','|---|---:|---:|---:|---:|']
        systems=[('B108 all B47',s)]+[(k,v['scores']) for k,v in s['comparisons'].items()]
        for label,v in sorted(systems,key=lambda pair:pair[1]['average']):
            lines.append('| '+label+' | '+' | '.join('{:.2f}% ({})'.format(v[k]['percent'],v[k]['count']) for k in ['correct','factually_correct','complete'])+' | {:.2f}% |'.format(v['average']))
        lines+=['']
    (EXP/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','generate','report']);p.add_argument('--family',choices=list(MODELS));p.add_argument('--endpoint');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=80);p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='generate':generate(a)
    else:report()
