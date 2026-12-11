"""Re-evaluate cached Ministral readers with format-tolerant section parsing."""
import argparse, concurrent.futures, hashlib, json, time
from pathlib import Path
import requests
from systems.b104_visdom_reader.run_visdom import extract_sections, final_answer, combine_prompt
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines')
EXP=ROOT/'experiments/b134_visdom_parser_fix'
SOURCE=ROOT/'experiments/b131_multifamily_base/evaluation/ministral3_3b'

def atomic(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)

def prepare():
    # Format tests include truncated sections and genuinely missing answers.
    for label in ['## Final Answer:', '## **Final Answer:**', '**FINAL ANSWER**:', '### final answer', '__Final Answer:__']:
        assert final_answer(label+'\nSchalke 04')=='Schalke 04',label
    assert extract_sections('**Evidence:**\nA table\n## **Chain of Thought:**\nunfinished')=={'Evidence':'A table','Chain of Thought':'unfinished','Answer':''}
    assert final_answer('## Analysis:\nWe might answer yes.')==''
    assert extract_sections('## Evidence:\nUseful partial evidence')['Evidence']=='Useful partial evidence'
    assert final_answer('## Final Answer:\n\n## Conclusion:\nNo answer')==''
    paths=sorted((SOURCE/'stages').glob('*.json'));assert len(paths)==2271
    recovered=0
    for p in paths:
        state=json.loads(p.read_text());old=json.loads((SOURCE/'visdom/records'/p.name).read_text())
        answer=final_answer(state['visdom_fusion']);recovered+=bool(answer)
        atomic(EXP/'evaluation/final_parse_only/records'/p.name,dict(id=old['id'],question=old['question'],dataset=old['dataset'],answer=answer,solve_response=state['visdom_fusion'],source=str(p),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),reference_used_by_generation=False))
    atomic(EXP/'MANIFEST.json',{'questions':2271,'family':'ministral3_3b','model':'mistralai-Ministral-3-3B-Instruct-2512-BF16','reader_tokens':512,'fusion_tokens':1000,'temperature':0,'reader_prompts':'unchanged; reuse exact cached raw readers','fusion_prompt':'unchanged combine_prompt; only parsed input sections corrected','reference_used_by_generation':False,'arms':['final_parse_only','reader_and_final_parse'],'final_parse_only_nonempty':recovered,'parser_sha256':hashlib.sha256((ROOT/'systems/b104_visdom_reader/run_visdom.py').read_bytes()).hexdigest()})
    print({'parser_tests':'passed','questions':len(paths),'recovered_final_answers':recovered},flush=True)

def generate(a):
    paths=sorted((SOURCE/'stages').glob('*.json'))[a.shard_index::a.num_shards]
    def one(p):
        dest=EXP/'evaluation/reader_and_final_parse/records'/p.name
        if dest.exists():return
        state=json.loads(p.read_text());old=json.loads((SOURCE/'visdom/records'/p.name).read_text())
        visual=extract_sections(state['visdom_visual']);textual=extract_sections(state['visdom_text'])
        payload={'model':'runner','messages':[{'role':'user','content':combine_prompt(old['question'],visual,textual)}],'max_tokens':1000,'temperature':0}
        start=time.perf_counter()
        for attempt in range(5):
            response=requests.post(a.endpoint,json=payload,timeout=900)
            if response.ok:break
            if attempt==4:response.raise_for_status()
            time.sleep(2**attempt)
        v=response.json();c=v['choices'][0];raw=c['message']['content'].strip()
        atomic(dest,dict(id=old['id'],question=old['question'],dataset=old['dataset'],answer=final_answer(raw),solve_response=raw,visual_response=visual,textual_response=textual,source=str(p),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),generation={'finish_reason':c.get('finish_reason'),'usage':v.get('usage',{}),'latency_seconds':time.perf_counter()-start,'max_tokens':1000},reference_used_by_generation=False))
        print(json.dumps({'id':old['id'],'answer_nonempty':bool(final_answer(raw))}),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(one,paths))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','generate']);p.add_argument('--endpoint');p.add_argument('--shard-index',type=int);p.add_argument('--num-shards',type=int);a=p.parse_args()
    prepare() if a.command=='prepare' else generate(a)
