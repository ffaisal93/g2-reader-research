#!/usr/bin/env python3
"""Frozen base-only six-system comparison at Qwen3.5 4B and 9B."""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, json, re, time
from pathlib import Path
from collections import Counter
from systems.b125_b108_all_b47.run import BM25
from systems.b82_modular_agent.build_datasets import PROMPTS
from systems.b82_modular_agent.run_modular_eval import visual_content, parse_page_ids
from systems.b23_evidence_family_sft.run import SYSTEM as ANSWER_SYSTEM
from systems.b126_b116_text_supplement.run import ROOT, BASE_SYSTEM, SOLVER, atomic, load, metrics
import requests
def post(endpoint,payload):
    for attempt in range(5):
        r=requests.post(endpoint,json=payload,timeout=900)
        if r.status_code==400:raise RuntimeError("Inference request rejected: "+r.text[:1800])
        if r.ok:return r.json()
        if attempt==4:r.raise_for_status()
        time.sleep(2**attempt)
from systems.b127_draft_aware_text_supplement.run import TEXT_SYSTEM as DRAFT_TEXT_SYSTEM
from systems.b105_prompt_b82_vt.run_shared_search import TEXT_SYSTEM, VISUAL_PRIORITY_SYSTEM
from systems.b104_visdom_reader.run_visdom import GENERIC_QA_PROMPT, reader_prompt, extract_sections, combine_prompt, final_answer as visdom_answer
EXP=ROOT/'experiments/b131_multifamily_base'
MODEL_INFO=json.loads((EXP/'MODELS.json').read_text())
MODELS={f:r['path'] for f,r in MODEL_INFO.items()}
ARMS=['base','visdom','b116_visual','b116_text']
NAMES={'base':'Base direct','visdom':'VisDoM — base reader','b116_visual':'B116 visual-only','b116_text':'B116 + text'}

def prepare():
    source=[json.loads(l) for l in (ROOT/'experiments/b104_visdom_reader_2271/data/full2271_diagnostic.jsonl').open()]
    retrieval={r['id']:r['chunks'] for p in (ROOT/'experiments/b109_visdom_b47_generic_2271/retrieval').glob('*/retrieval.jsonl') for l in p.open() for r in [json.loads(l)]}
    assert len(source)==len(retrieval)==2271
    rows=[]
    for d in source:
        q=d['question_id']; assert len(d['candidate_pages'])==5 and len(retrieval[q])==5
        for p in d['candidate_pages']:assert Path(p['path']).is_file(),p
        rows.append({'id':q,'question':d['question'],'dataset':d['dataset'],'candidate_pages':d['candidate_pages'],'visdom_chunks':retrieval[q]})
    (EXP/'data').mkdir(parents=True,exist_ok=True)
    (EXP/'data/questions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    for f,m in MODELS.items():
        config=json.loads((Path(m)/'config.json').read_text());assert config['model_type'] in ['smolvlm','mistral3','gemma3','internvl']
        assert list(Path(m).glob('*.safetensors'))
    prompts={**PROMPTS,'direct':ANSWER_SYSTEM,'text':TEXT_SYSTEM,'draft_text':DRAFT_TEXT_SYSTEM,'b108_solve':VISUAL_PRIORITY_SYSTEM,'b116_solve':BASE_SYSTEM,'supplement_solve':SOLVER,'visdom_answer_instruction':GENERIC_QA_PROMPT}
    atomic(EXP/'MANIFEST.json',{'questions':2271,'models':MODELS,'arms':NAMES,'all_roles':'corresponding untrained base model; freshly generated model-specific drafts, SEARCH, LOCATE and evidence notes',
       'reference_used_by_generation':False,'thinking':False,'pixels':1003520,'visual_pages':5,'text_chunks':5,
       'budgets':{'direct':256,'search':160,'locate':192,'visual_ground':320,'text_ground':512,'solver':512,'visdom_readers':512,'visdom_fusion':1000},
       'retrieval':'same frozen visual top-five pages as 2B comparisons; VisDoM original-question BM25 top-five reused; B108/B116 BM25 top-five freshly retrieved with each model own SEARCH',
       'prompts':prompts,'prompt_sha256':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in prompts.items()}})

def generate(a):
    rows=[json.loads(l) for l in (EXP/'data/questions.jsonl').open()]
    rows=[r for i,r in enumerate(rows) if i%a.num_shards==a.shard_index]
    indexes={d:BM25(d) for d in {r['dataset'] for r in rows}}
    def one(r):
        stem=hashlib.sha256(r['id'].encode()).hexdigest()+'.json'
        if all((EXP/'evaluation'/a.family/arm/'records'/stem).exists() for arm in ARMS):return r['id']
        checkpoint=EXP/'evaluation'/a.family/'stages'/stem
        state=json.loads(checkpoint.read_text()) if checkpoint.exists() else {'id':r['id'],'generation':{}}
        def stage(name,system,content,tokens):
            if name not in state:
                messages=([{'role':'system','content':system}] if system is not None else [])+[{'role':'user','content':content}]
                start=time.perf_counter();payload={'model':'runner','messages':messages,'temperature':0,'max_tokens':tokens}
                if a.family!='ministral3_3b':payload['chat_template_kwargs']={'enable_thinking':False}
                v=post(a.endpoint,payload);c=v['choices'][0]
                state[name]=c['message']['content'].strip();state['generation'][name]={'finish_reason':c.get('finish_reason'),'usage':v.get('usage',{}),'latency_seconds':time.perf_counter()-start,'max_tokens':tokens};atomic(checkpoint,state)
            return state[name]
        def emit(arm,answer,raw):
            dest=EXP/'evaluation'/a.family/arm/'records'/stem
            if not dest.exists():
                atomic(dest,{'id':r['id'],'question':r['question'],'dataset':r['dataset'],'answer':answer,'solve_response':raw,'family':a.family,'arm':arm,'checkpoint':MODELS[a.family],
                    'direct_answer_draft':state.get('direct'),'search':state.get('search'),'visual_page_ids':state.get('visual_page_ids'),
                    'visual_evidence':state.get('visual_evidence'),'text_evidence':state.get('text_evidence'),'draft_aware_text':state.get('draft_aware_text'),
                    'generation':state['generation'],'reference_used_by_generation':False})
        pages=visual_content(r['candidate_pages'],'Question: '+r['question'],1003520)
        draft=stage('direct',ANSWER_SYSTEM,pages,256);emit('base',draft,draft)
        search=stage('search',PROMPTS['search'],'Original question: '+r['question'],160)
        locate=stage('locate',PROMPTS['locate'],pages[:-1]+[{'type':'text','text':'Original question: {}\nEvidence request: {}'.format(r['question'],search)}],192)
        ids=parse_page_ids(locate,[p['id'] for p in r['candidate_pages']]) or [p['id'] for p in r['candidate_pages']]
        state['visual_page_ids']=ids
        visual=stage('visual_evidence',PROMPTS['ground'],visual_content([p for p in r['candidate_pages'] if p['id'] in ids],'Question: '+r['question'],1003520),320)
        if 'retrieved_chunks' not in state:state['retrieved_chunks']=indexes[r['dataset']].retrieve(search);atomic(checkpoint,state)
        context='\n\n'.join('Rank {}, document {}, chunk-{}:\n{}'.format(c['rank'],c['document'],c['rank_in_document'],c['text']) for c in state['retrieved_chunks'])
        text=stage('text_evidence',TEXT_SYSTEM,'Original question:\n{}\n\nEvidence request generated by B82 SEARCH:\n{}\n\nRetrieved chunks:\n{}'.format(r['question'],search,context),512)
        for arm,t in [('b116_visual',''),('b116_text',text)]:
            if arm=='b108':
                system=VISUAL_PRIORITY_SYSTEM;user='Question:\n{}\n\nDirect answer draft (untrusted):\n{}\n\nVisual evidence from selected pages {}:\n{}\n\nTextual evidence retrieved with the same B82 SEARCH request:\n{}'.format(r['question'],draft,ids,visual,t)
            else:
                system=BASE_SYSTEM if arm=='b116_visual' else SOLVER
                user='Original question:\n{}\n\nDirect visual answer draft:\n{}\n\nGrounded evidence note:\n{}'.format(r['question'],draft,visual)
                if arm!='b116_visual':user+='\n\nSupplementary textual evidence (missing requested items only):\n'+t
            raw=stage(arm+'_solve',system,user,512)
            found=re.search(r'final_answer\s*:\s*(.*)',raw,re.I|re.S);answer=(found.group(1) if found else raw).strip()
            if answer.startswith('[') and answer.endswith(']'):answer=answer[1:-1].strip()
            emit(arm,answer,raw)
        vp=reader_prompt(r['question'],GENERIC_QA_PROMPT,'visual')
        visual_raw=stage('visdom_visual',None,[{'type':'image_url','image_url':p['image_url']} for p in pages if p['type']=='image_url']+[{'type':'text','text':vp}],512)
        contexts='\n- '.join(c['text'] for c in r['visdom_chunks'])
        text_raw=stage('visdom_text',None,reader_prompt(r['question'],GENERIC_QA_PROMPT,'text',contexts),512)
        combined=stage('visdom_fusion',None,combine_prompt(r['question'],extract_sections(visual_raw),extract_sections(text_raw)),1000)
        emit('visdom',visdom_answer(combined),combined)
        return r['id']
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i,q in enumerate(pool.map(one,rows),1):print(json.dumps({'done':i,'total':len(rows),'id':q,'family':a.family}),flush=True)

def report():
    results={};lines=['# Base-only comparison: additional vision-language families','',
       'Gemma-4-E4B has 4.5B effective parameters, approximately 8B including embeddings. SmolVLM2 uses its native 8,192-token context limit; InternVL uses a 32,768-token input context cap to accommodate its native image tokenization; other servers cap input context at 16,384. The source JPEG pixel cap and page selection are matched, while architecture-specific vision tokenization remains native. Full 2,271-question VisDoMBench; identical visual pages and 1,003,520-pixel cap. All model roles freshly generated with the corresponding base checkpoint; no adapters. Thinking off. Text GROUND and B108/B116 final SOLVE use 512 tokens. VisDoM retains the shared dataset-independent instruction and released 512-token readers / 1,000-token fusion. Sorted by ascending average of Strict, Factual and Complete. Parallel rounds describe the deployment dependency schedule, not measured latency.','']
    for f in MODELS:
        if not all(len(list((EXP/'evaluation'/f/a/'judgments').glob('*.json')))==2271 for a in ARMS):continue
        results[f]={}
        for arm in ARMS:
            source=EXP/'evaluation'/f/arm
            correction=ROOT/'experiments/b134_visdom_parser_fix'
            if f=='ministral3_3b' and arm=='visdom' and (correction/'READY.json').exists():
                source=correction/'evaluation/reader_and_final_parse'
            p=load(source/'records');j=load(source/'judgments','question_id')
            assert len(p)==len(j)==2271 and set(p)==set(j),(f,arm,len(p),len(j))
            results[f][arm]=metrics(j.values())
            results[f][arm]['by_dataset']={d:metrics(r for r in j.values() if r['dataset']==d) for d in sorted({r['dataset'] for r in j.values()})}
        label=MODEL_INFO[f]['label']
        lines+=['## Base-only comparison: '+label,'','| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |','|---|---|---|---:|---:|---:|---:|']
        def row(arm,s,best=False):
            name=NAMES[arm];ingestion='Visual' if arm in ['base','b116_visual'] else 'Visual + text'
            calls={'base':'1 → 1 round','visdom':'3; one parallel pair → 2 rounds','b116_visual':'5; one parallel pair → 4 rounds'}.get(arm,'6; two parallel pairs → 4 rounds')
            values=[('Best overall by average: '+name) if best else name,ingestion,calls]+['{:.2f}%'.format(s[k]['percent']) for k in ['correct','factually_correct','complete']]+['{:.2f}%'.format(s['average'])]
            return '| '+' | '.join('**'+v+'**' if best else v for v in values)+' |'
        ordered=sorted(results[f],key=lambda arm:results[f][arm]['average'])
        lines += [row(arm,results[f][arm]) for arm in ordered]+[row(ordered[-1],results[f][ordered[-1]],True),'']
        if f=='ministral3_3b' and (ROOT/'experiments/b134_visdom_parser_fix/READY.json').exists():
            lines += ['Ministral VisDoM uses corrected Markdown section parsing and regenerated fusion from the exact cached raw readers. Reader/fusion prompts and token budgets are unchanged. The original failed-format results are preserved; see `experiments/b134_visdom_parser_fix/RESULTS.json`.','']
    assert results,'No models fully judged yet'
    atomic(EXP/'RESULTS.json',{'status':'complete' if len(results)==len(MODELS) else 'partial','questions':2271,'models':MODELS,'families':results})
    lines.insert(2,'Scoring validation: empty final answers are deterministic failures for Strict, Factual and Complete. Original raw LLM judgments are preserved; derived metrics apply the empty-answer guard.')
    content='\n'.join(lines)+'\n';(EXP/'RESULTS.md').write_text(content)
    target=ROOT/'training_packets/qwen35_b40_b47_optimized_20261022/CURRENT_FULL_EVAL_TABLE.md'
    text=target.read_text();start='<!-- B131 OTHER VISION FAMILIES START -->';end='<!-- B131 OTHER VISION FAMILIES END -->'
    block=start+'\n\n'+content+'\n'+end
    if start in text:
        assert end in text;text=text[:text.index(start)]+block+text[text.index(end)+len(end):]
    else:
        anchor='## Organized comparison: trained B47 with prompt-based supporting roles'
        assert anchor in text;text=text.replace(anchor,block+'\n\n'+anchor,1)
    backup=EXP/'TABLE_BEFORE_SCALE_UPDATE.md'
    if not backup.exists():backup.write_text(target.read_text())
    temp=target.with_suffix('.b129.tmp');temp.write_text(text);temp.replace(target)
    print(content)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','generate','report']);p.add_argument('--family',choices=list(MODELS));p.add_argument('--endpoint');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=80);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='generate':generate(a)
    else:
        import fcntl
        with (ROOT/'experiments/RESULT_TABLE_UPDATE.lock').open('a') as table_lock:
            fcntl.flock(table_lock,fcntl.LOCK_EX)
            report()
