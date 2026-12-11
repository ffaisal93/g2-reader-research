#!/usr/bin/env python3
"""B116 plus text restricted to missing requested information; frozen inputs."""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from systems.b121_b116_component_matrix.run import post
from systems.b105_prompt_b82_vt.run_shared_search import TEXT_SYSTEM

ROOT=Path(__file__).resolve().parents[2]
EXP=ROOT/'experiments/b126_b116_text_supplement'
BASE_SYSTEM=(ROOT/'experiments/b121_b116_component_matrix/PROMPT.txt').read_text().strip()
SUPPLEMENT_RULE='''Supplementary textual evidence has one restricted role: fill an explicitly
requested answer item left unanswered by both the draft and the visual evidence. It must
explicitly support the same entity, field, and condition. Never use text to replace, remove,
or reinterpret an item already answered by the visual draft or visual evidence. Greater
textual detail does not by itself mean a requested item is missing. Text cannot trigger a
correction to an existing visual answer. Ignore irrelevant text and not-found statements.
Do not add unsolicited background or explanations from text. If no requested item is missing,
make no textual additions and follow the original visual-only editing rules.'''
SOLVER=BASE_SYSTEM.replace('and a grounded evidence note.','a grounded visual evidence note, and optional supplementary textual evidence.')
SOLVER=SOLVER.replace('Return exactly one line beginning with:',SUPPLEMENT_RULE+'\n\nReturn exactly one line beginning with:')
ARMS=['visual_only_512','cached_text384','regenerated_text512']
DISPLAY_NAMES={'visual_only_512':'B116 visual-only — solver 512',
    'cached_text384':'B116 + text — text 384 / solver 512',
    'regenerated_text512':'B116 + text — text 512 / solver 512',
    'draft_aware_text512':'B116 + draft-aware text — text 512 / solver 512',
    'b116_original192':'B116 visual-only — solver 192',
    'b108':'B108 — text 384 / solver 384','visdom_base':'VisDoM base'}
MODELS={'q3':str(ROOT.parent/'models/Qwen-Qwen3-VL-2B-Instruct'),'q35':str(ROOT.parent/'models/Qwen-Qwen3.5-2B')}

_RECORD_ANSWERS = {}

def load(path,key='id'):
    rows = {r[key]:r for p in path.glob('*.json') for r in [json.loads(p.read_text())]}
    if path.name == 'records':
        _RECORD_ANSWERS[str(path.absolute())] = {q:r.get('answer') for q,r in rows.items()}
    if path.name == 'judgments':
        # A missing response is an inference/format failure, regardless of an
        # LLM judge's hallucinated assessment of an empty candidate. Preserve
        # the on-disk raw judgment and expose this override in derived reports.
        record_dir = path.parent / 'records'
        cache_key = str(record_dir.absolute())
        if cache_key not in _RECORD_ANSWERS and record_dir.is_dir():
            load(record_dir)
        candidates = _RECORD_ANSWERS.get(cache_key, {})
        for q, row in rows.items():
            if q in candidates:
                candidate = candidates[q]
                if not isinstance(candidate, str) or not candidate.strip():
                    row['judge_before_empty_answer_guard'] = dict(row['judge'])
                    row['judge'] = {'correct':False,'factually_correct':False,'complete':False,
                                    'rationale':'Empty candidate: deterministic inference/format failure.'}
                    row['validation_override'] = 'empty_answer'
    return rows

def atomic(p,row):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp');t.write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n');t.replace(p)

def prepare():
    rows=[json.loads(l) for l in (ROOT/'experiments/b104_visdom_reader_2271/data/full2271_diagnostic.jsonl').open()]
    ids={r['question_id'] for r in rows};assert len(ids)==2271
    (EXP/'data').mkdir(parents=True,exist_ok=True);(EXP/'logs').mkdir(exist_ok=True)
    for f in MODELS:
        source=load(ROOT/('experiments/b108_visual_priority_b82_vt_'+f+'_2271/evaluation/records'))
        visual=load(ROOT/('experiments/b121_b116_component_matrix/evaluation/'+f+'_direct_base_b82_base/records'))
        assert set(source)==set(visual)==ids
        data=[]
        for d in rows:
            q=d['question_id'];r=source[q];v=visual[q]
            assert r['question']==d['question']
            assert r['direct_answer_draft']==v['direct_answer_draft'] and r['visual_evidence']==v['evidence'],q
            assert len(r['retrieved_chunks'])==5,q
            data.append({k:r[k] for k in ['id','dataset','question','direct_answer_draft','search','visual_evidence','visual_page_ids','text_evidence','retrieved_chunks']})
        (EXP/('data/'+f+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in data))
        pilot=load(ROOT/('experiments/b123_supported_preservation/pilot_solver512/'+f+'/original_visual/records'))
        for q,r in pilot.items():
            stem=hashlib.sha256(q.encode()).hexdigest()+'.json'
            atomic(EXP/('evaluation/'+f+'/visual_only_512/records')/stem,{**r,'arm':'visual_only_512','reused_from':'b123 original visual 512'})
    (EXP/'SOLVER_PROMPT.txt').write_text(SOLVER+'\n');(EXP/'TEXT_PROMPT.txt').write_text(TEXT_SYSTEM+'\n')
    atomic(EXP/'MANIFEST.json',{'questions':2271,'families':MODELS,'arms':ARMS,'solver_tokens':512,'regenerated_text_tokens':512,
        'cached_text_tokens':384,'text_prompt':'exact original B108 TEXT_SYSTEM; only output cap changes',
        'solver_policy':'B116 visual corrections unchanged; text fills missing requested items only, never overwrites existing visual answers',
        'visual_only_control':'original B116 prompt at 512, reusing 200 matched cached pilot outputs per family',
        'upstream_reused':'direct draft, SEARCH, LOCATE selection, visual GROUND, shared-SEARCH BM25 top-five chunks',
        'all_roles':'base; no B47 and no trained B82 adapters','thinking':False,'reference_used_by_generation':False,
        'solver_prompt_sha256':hashlib.sha256(SOLVER.encode()).hexdigest(),'text_prompt_sha256':hashlib.sha256(TEXT_SYSTEM.encode()).hexdigest()})

def generate(a):
    rows=[json.loads(l) for l in (EXP/('data/'+a.family+'.jsonl')).open()]
    rows=[r for i,r in enumerate(rows) if i%a.num_shards==a.shard_index]
    def request(system,user,tokens):
        start=time.perf_counter();v=post(a.endpoint,{'model':'base','messages':[{'role':'system','content':system},{'role':'user','content':user}],
            'temperature':0,'max_tokens':tokens,'chat_template_kwargs':{'enable_thinking':False}})
        c=v['choices'][0]
        return c['message']['content'].strip(),{'finish_reason':c.get('finish_reason'),'usage':v.get('usage',{}),'latency_seconds':time.perf_counter()-start}
    def one(r):
        q=r['id'];stem=hashlib.sha256(q.encode()).hexdigest()+'.json'
        for arm in ARMS:
            dest=EXP/('evaluation/'+a.family+'/'+arm+'/records')/stem
            if dest.exists():continue
            text='';text_meta=None
            if arm=='cached_text384':text=r['text_evidence']
            elif arm=='regenerated_text512':
                tp=EXP/('evaluation/'+a.family+'/text512/records')/stem
                if tp.exists():tr=json.loads(tp.read_text());text=tr['text_evidence'];text_meta=tr['generation']
                else:
                    context='\n\n'.join('Rank {}, document {}, chunk-{}:\n{}'.format(c['rank'],c['document'],c['rank_in_document'],c['text']) for c in r['retrieved_chunks'])
                    user='Original question:\n{}\n\nEvidence request generated by B82 SEARCH:\n{}\n\nRetrieved chunks:\n{}'.format(r['question'],r['search'],context)
                    text,text_meta=request(TEXT_SYSTEM,user,512)
                    atomic(tp,{'id':q,'dataset':r['dataset'],'question':r['question'],'text_evidence':text,'generation':text_meta,
                        'source_chunks_sha256':hashlib.sha256(context.encode()).hexdigest(),'reference_used_by_generation':False})
            user='Original question:\n{}\n\nDirect visual answer draft:\n{}\n\nGrounded evidence note:\n{}'.format(r['question'],r['direct_answer_draft'],r['visual_evidence'])
            if arm!='visual_only_512':user+='\n\nSupplementary textual evidence (missing requested items only):\n'+text
            raw,gm=request(BASE_SYSTEM if arm=='visual_only_512' else SOLVER,user,512)
            found=re.search(r'final_answer\s*:\s*(.*)',raw,re.I|re.S);answer=(found.group(1) if found else raw).strip()
            if answer.startswith('[') and answer.endswith(']'):answer=answer[1:-1].strip()
            atomic(dest,{'id':q,'dataset':r['dataset'],'question':r['question'],'answer':answer,'solve_response':raw,
                'arm':arm,'family':a.family,'checkpoint':MODELS[a.family],'direct_answer_draft':r['direct_answer_draft'],
                'visual_evidence':r['visual_evidence'],'text_evidence':text,'visual_page_ids':r['visual_page_ids'],
                'source_visual_sha256':hashlib.sha256((r['direct_answer_draft']+'\n'+r['visual_evidence']).encode()).hexdigest(),
                'generation':{'text':text_meta,'solve':gm},'solver_tokens':512,'reference_used_by_generation':False})
        return q
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i,q in enumerate(pool.map(one,rows),1):print(json.dumps({'done':i,'total':len(rows),'id':q,'family':a.family}),flush=True)

def metrics(j):
    rows=list(j);out={'n':len(rows)}
    out['validation_overrides']=dict(Counter(r['validation_override'] for r in rows if r.get('validation_override')))
    for k in ['correct','factually_correct','complete']:
        n=sum(r['judge'][k] for r in rows);out[k]={'count':n,'percent':100*n/len(rows)}
    out['average']=sum(out[k]['percent'] for k in ['correct','factually_correct','complete'])/3
    return out

def report():
    out={'questions':2271,'status':'complete','families':{}}
    old={r.get('id',r.get('question_id')) for l in (ROOT/'experiments/b82_modular_agent/data/complete1514.jsonl').open() for r in [json.loads(l)]}
    pilot={r['id'] for r in json.loads((ROOT/'experiments/b117_preserving_text/pilot/MANIFEST.json').read_text())}
    for f in MODELS:
        systems={arm:load(EXP/('evaluation/'+f+'/'+arm+'/judgments'),'question_id') for arm in ARMS}
        baseline=systems['visual_only_512'];assert len(baseline)==2271
        result={}
        for arm,j in systems.items():
            preds=load(EXP/('evaluation/'+f+'/'+arm+'/records'))
            assert set(j)==set(baseline)==set(preds),(f,arm,len(j),len(preds))
            result[arm]=metrics(j.values())
            result[arm]['vs_visual512']={k:{'repairs':sum(j[q]['judge'][k] and not baseline[q]['judge'][k] for q in j),
                'harms':sum(baseline[q]['judge'][k] and not j[q]['judge'][k] for q in j)} for k in ['correct','factually_correct','complete']}
            result[arm]['scopes']={'original1514':metrics(r for q,r in j.items() if q in old),'new757':metrics(r for q,r in j.items() if q not in old),
                'pilot200':metrics(r for q,r in j.items() if q in pilot),'remaining2071':metrics(r for q,r in j.items() if q not in pilot)}
            result[arm]['by_dataset']={d:metrics(r for r in j.values() if r['dataset']==d) for d in sorted({r['dataset'] for r in j.values()})}
            result[arm]['solver_finish_reasons']=dict(Counter(r['generation']['solve']['finish_reason'] for r in preds.values()))
            if arm!='visual_only_512':
                basepreds=load(EXP/('evaluation/'+f+'/visual_only_512/records'))
                identical={q for q in j if preds[q]['answer'].strip()==basepreds[q]['answer'].strip()}
                result[arm]['identical_to_visual512']={'n':len(identical),'strict_judge_disagreements':sum(j[q]['judge']['correct']!=baseline[q]['judge']['correct'] for q in identical)}
        result['references']={}
        for label,path in [('b108',ROOT/('experiments/b108_visual_priority_b82_vt_'+f+'_2271/evaluation/judgments')),
                           ('b116_original192',ROOT/('experiments/b121_b116_component_matrix/evaluation/'+f+'_direct_base_b82_base/judgments')),
                           ('visdom_base',ROOT/('experiments/b106_visdom_generic_prompt_2271/evaluation/judgments/'+f))]:
            j=load(path,'question_id');assert set(j)==set(baseline);result['references'][label]=metrics(j.values())
        text=load(EXP/('evaluation/'+f+'/text512/records'));assert len(text)==2271
        result['text512_finish_reasons']=dict(Counter(r['generation']['finish_reason'] for r in text.values()))
        out['families'][f]=result
    atomic(EXP/'RESULTS.json',out)
    lines=['# B116 with missing-information-only textual supplementation','',
        'Full 2,271-question benchmark for base Qwen3-VL-2B-Instruct and Qwen3.5-2B. Cached visual drafts, SEARCH/LOCATE and visual grounding are unchanged. Same BM25 chunks in both text arms. Cached text was generated at 384 tokens; regenerated text uses the same original B108 textual-grounding prompt at 512. Both text arms use the same new solver prompt at 512. The original visual-only B116 solver is rerun at 512 as a budget-matched control. Thinking is off. Frozen Qwen3.5-27B judge; no reference answers enter generation.','']
    for f,data in out['families'].items():
        lines+=['## '+f,'','| System | Strict | Factual | Complete | Average |','|---|---:|---:|---:|---:|']
        scores=[(arm,data[arm]) for arm in ARMS]+list(data['references'].items())
        for label,s in sorted(scores,key=lambda p:p[1]['average']):
            lines.append('| '+DISPLAY_NAMES.get(label,label)+' | '+' | '.join('{:.2f}% ({})'.format(s[k]['percent'],s[k]['count']) for k in ['correct','factually_correct','complete'])+' | {:.2f}% |'.format(s['average']))
        lines+=['']
    (EXP/'RESULTS.md').write_text('\n'.join(lines)+'\n');print(json.dumps(out,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','generate','report']);p.add_argument('--family',choices=list(MODELS));p.add_argument('--endpoint');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=80);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='generate':generate(a)
    else:report()
