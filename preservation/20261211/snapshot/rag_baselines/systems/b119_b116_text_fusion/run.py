#!/usr/bin/env python3
"""Replace VisDoM's visual branch with frozen B116; preserve its fusion prompt."""
import argparse
import hashlib
import json
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
EXP=ROOT/'experiments/b119_b116_text_fusion'
PILOT=ROOT/'experiments/b117_preserving_text/pilot'


def load(folder,key='id'):
    return {r[key]:r for p in Path(folder).glob('*.json') for r in [json.loads(p.read_text())]}


def generate(args):
    import requests
    from systems.b104_visdom_reader.run_visdom import combine_prompt, final_answer
    visual=load(ROOT/'experiments/b116_simple_preserving_solver/full/q35/records')
    text_root=ROOT/('experiments/b109_visdom_b47_generic_2271' if args.arm=='b47_fusion' else 'experiments/b106_visdom_generic_prompt_2271')
    text=load(text_root/'evaluation/q35/records')
    ids=sorted(r['id'] for r in json.loads((PILOT/'MANIFEST.json').read_text()))
    ids=[q for i,q in enumerate(ids) if i%args.num_shards==args.shard_index]
    output=EXP/('pilot/'+args.arm+'/records'); output.mkdir(parents=True,exist_ok=True)
    for i,q in enumerate(ids,1):
        dest=output/(hashlib.sha256(q.encode()).hexdigest()+'.json')
        if dest.exists(): continue
        v,t=visual[q],text[q]
        visual_response={'Evidence':v['evidence'], 'Chain of Thought':'Not provided.', 'Answer':v['answer']}
        textual_response=t['textual_response']
        prompt=combine_prompt(v['question'],visual_response,textual_response)
        payload={'model':'qwen35_2b_base','messages':[{'role':'user','content':prompt}],
                 'temperature':0,'max_tokens':1000,'chat_template_kwargs':{'enable_thinking':False}}
        for attempt in range(5):
            try:
                start=time.perf_counter(); response=requests.post(args.endpoint,json=payload,timeout=900);response.raise_for_status()
                result=response.json();break
            except requests.RequestException:
                if attempt==4: raise
                time.sleep(2**attempt)
        choice=result['choices'][0];raw=choice['message']['content'].strip();answer=final_answer(raw)
        row={'id':q,'question':v['question'],'dataset':v['dataset'],'answer':answer,
             'baseline_b116_answer':v['answer'],'visual_response':visual_response,'textual_response':textual_response,
             'combined_raw':raw,'arm':args.arm,'model_checkpoint':'optimized_q35_b47_raw' if args.arm=='b47_fusion' else 'base_qwen35_2b',
             'framework':'B116 visual branch + independent original-question BM25 text reader + unchanged VisDoM fusion prompt',
             'reference_used_by_generation':False,'text_reader_source':str(text_root),
             'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),
             'generation':{'finish_reason':choice.get('finish_reason'),'usage':result.get('usage',{}),'latency_seconds':time.perf_counter()-start}}
        tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n');tmp.replace(dest)
        print(json.dumps({'arm':args.arm,'done':i,'total':len(ids),'id':q}),flush=True)


def report():
    base=load(ROOT/'experiments/b116_simple_preserving_solver/full/q35/judgments','question_id')
    vis=load(ROOT/'experiments/b109_visdom_b47_generic_2271/evaluation/judgments/q35','question_id')
    ids={r['id'] for r in json.loads((PILOT/'MANIFEST.json').read_text())}
    groups={n:{q for q in ids if bool(base[q]['judge']['correct'])==b and bool(vis[q]['judge']['correct'])==v} for n,b,v in [('b116_only',True,False),('visdom_only',False,True),('both',True,True),('neither',False,False)]}
    result={'n':200,'groups':{n:len(q) for n,q in groups.items()},'arms':{}}
    for arm,j in [('b116',base),('visdom_b47',vis)]+[(a,load(EXP/('pilot/'+a+'/judgments'),'question_id')) for a in ['base_fusion','b47_fusion']]:
        assert ids<=set(j),(arm,len(j))
        data={'scores':{},'group_correct':{n:sum(j[q]['judge']['correct'] for q in qq) for n,qq in groups.items()}}
        for k in ['correct','factually_correct','complete']:
            count=sum(j[q]['judge'][k] for q in ids)
            repair=sum(j[q]['judge'][k] and not base[q]['judge'][k] for q in ids)
            harm=sum(base[q]['judge'][k] and not j[q]['judge'][k] for q in ids)
            data['scores'][k]={'count':count,'percent':100*count/len(ids),'repairs_vs_b116':repair,'harms_vs_b116':harm,'net':repair-harm}
        result['arms'][arm]=data
    (EXP/'pilot/RESULTS.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['generate','report']);p.add_argument('--arm',choices=['base_fusion','b47_fusion']);p.add_argument('--endpoint');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=4)
    a=p.parse_args()
    if a.action=='report':report()
    else:generate(a)
