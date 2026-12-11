#!/usr/bin/env python3
"""Frozen B116 prompt over a 2x2 direct/B82 component matrix in two families."""
import argparse
import ast
import concurrent.futures
import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
EXP=ROOT/'experiments/b121_b116_component_matrix'
SCRATCH=ROOT.parent
SOURCES={
 'q3_base':['experiments/b85_b82_qwen3_qwen35_comparison/evaluation/prompt_qwen3_b82/records','experiments/b102_full_visdombench_2271/evaluation/q3_prompt_b82/records'],
 'q3_trained':['experiments/b82_modular_agent/evaluation/complete1514_selected/records','experiments/b102_full_visdombench_2271/evaluation/q3_trained_b82/records'],
 'q35_base':['experiments/b85_b82_qwen3_qwen35_comparison/evaluation/prompt_qwen35_b82/records','experiments/b102_full_visdombench_2271/evaluation/q35_prompt_b82/records'],
 'q35_trained':['experiments/b83_qwen35_2b_live_router/evaluation/complete1514/lr5e5/b82/records','experiments/b102_full_visdombench_2271/evaluation/q35_trained_b82/records']}
MODELS={
 'q3_base':str(SCRATCH/'models/Qwen-Qwen3-VL-2B-Instruct'),
 'q3_trained':str(ROOT/'eval_packets/b40_b47_b79_b80_frontier_eval_20261020/models_deploy/b47'),
 'q35_base':str(SCRATCH/'models/Qwen-Qwen3.5-2B'),
 'q35_trained':str(ROOT/'experiments/b83_qwen35_2b_live_router/merged_models/lr5e5/solve')}
ADAPTER=ROOT/'experiments/b82_modular_agent/adapters/solve'
ARMS=[f+'_direct_'+d+'_b82_'+b for f in ['q3','q35'] for b in ['base','trained'] for d in ['base','b47']]
REUSED='q35_direct_base_b82_base'
METRICS=['correct','factually_correct','complete']


def read_rows(paths):
    out={}
    for directory in paths:
        for path in (ROOT/directory).glob('*.json'):
            row=json.loads(path.read_text());qid=row['id']
            assert qid not in out,(directory,qid)
            out[qid]=(row,path)
    assert len(out)==2271,(paths,len(out))
    return out


def record_path(arm,qid,kind='records'):
    name=hashlib.sha256(qid.encode()).hexdigest()+'.json' if kind=='records' else 'matrix__'+qid+'.json'
    return EXP/'evaluation'/arm/kind/name


def atomic(path,row):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def prepare():
    EXP.mkdir(parents=True,exist_ok=True);(EXP/'data').mkdir(exist_ok=True)
    tree=ast.parse((ROOT/'systems/b116_simple_preserving_solver/run.py').read_text())
    system=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SYSTEM' for t in n.targets))
    (EXP/'PROMPT.txt').write_text(system)
    banks={k:read_rows(v) for k,v in SOURCES.items()}
    reference_ids=set(banks['q35_base'])
    assert all(set(b)==reference_ids for b in banks.values())
    manifests={}
    for family in ['q3','q35']:
        base,trained=banks[family+'_base'],banks[family+'_trained']
        for q in reference_ids:
            assert base[q][0]['question']==trained[q][0]['question']
        for kind in ['base','trained']:
            bank=family+'_'+kind
            rows=[]
            for q in sorted(reference_ids):
                evidence,evidence_source=banks[bank][q]
                rows.append({'id':q,'dataset':evidence['dataset'],'question':evidence['question'],
                    'evidence':evidence['evidence'],'search':evidence['search'],'locate':evidence['locate'],
                    'predicted_page_ids':evidence['predicted_page_ids'],
                    'direct_base':base[q][0]['direct_answer_draft'],'direct_b47':trained[q][0]['direct_answer_draft'],
                    'source_evidence':str(evidence_source),'source_direct_base':str(base[q][1]),'source_direct_b47':str(trained[q][1]),
                    'cached_generation':{'evidence_stages':evidence.get('generation',{}),
                        'direct_base':base[q][0].get('generation',{}).get('direct'),
                        'direct_b47':trained[q][0].get('generation',{}).get('direct')}})
            (EXP/'data'/(bank+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
            manifests[bank]={'questions':len(rows),'evidence_sources':SOURCES[bank],
                'solver_checkpoint':MODELS[bank],'solver_adapter':str(ADAPTER) if bank=='q3_trained' else None}
    predictions=ROOT/'experiments/b116_simple_preserving_solver/full/q35/records'
    judgments=ROOT/'experiments/b116_simple_preserving_solver/full/q35/judgments'
    jmap={r['question_id']:(r,p) for p in judgments.glob('*.json') for r in [json.loads(p.read_text())]}
    for p in predictions.glob('*.json'):
        r=json.loads(p.read_text());q=r['id'];source=banks['q35_base'][q][0]
        assert r['direct_answer_draft']==source['direct_answer_draft'] and r['evidence']==source['evidence']
        dest=record_path(REUSED,q)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():dest.symlink_to(p)
        j,jp=jmap[q]
        dest=record_path(REUSED,q,'judgments');dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():dest.symlink_to(jp)
    assert len(list((EXP/'evaluation'/REUSED/'records').glob('*.json')))==2271
    manifest={'questions':2271,'arms':ARMS,'reused_arm':REUSED,'new_solver_calls':2271*7,
        'solver_prompt_sha256':hashlib.sha256(system.encode()).hexdigest(),'max_tokens':192,'temperature':0,'thinking':False,
        'visual_pixels_per_image':1003520,'textual_retrieval':False,
        'trained_b82_definition':'cached trained SEARCH/LOCATE/GROUND; trained SOLVE checkpoint with the exact B116 preserving prompt',
        'banks':manifests}
    atomic(EXP/'MANIFEST.json',manifest)
    print(json.dumps(manifest,indent=2))


def post(endpoint,payload):
    import requests
    for attempt in range(5):
        try:
            response=requests.post(endpoint,json=payload,timeout=900);response.raise_for_status();return response.json()
        except requests.RequestException:
            if attempt==4:raise
            time.sleep(2**attempt)


def generate(args):
    family,kind=args.bank.split('_');system=(EXP/'PROMPT.txt').read_text()
    rows=[json.loads(line) for line in (EXP/'data'/(args.bank+'.jsonl')).open()]
    rows=[r for i,r in enumerate(rows) if i%args.num_shards==args.shard_index]
    model='solve' if args.bank=='q3_trained' else 'solver'
    tasks=[(r,d) for r in rows for d in ['base','b47'] if family+'_direct_'+d+'_b82_'+kind!=REUSED]
    def one(task):
        r,d=task;arm=family+'_direct_'+d+'_b82_'+kind;path=record_path(arm,r['id'])
        if path.exists():return {'id':r['id'],'arm':arm,'status':'cached'}
        draft=r['direct_'+d]
        prompt='Original question:\n{}\n\nDirect visual answer draft:\n{}\n\nGrounded evidence note:\n{}'.format(r['question'],draft,r['evidence'])
        payload={'model':model,'messages':[{'role':'system','content':system},{'role':'user','content':prompt}],
            'temperature':0,'max_tokens':192,'chat_template_kwargs':{'enable_thinking':False}}
        start=time.perf_counter();value=post(args.endpoint,payload);choice=value['choices'][0];raw=choice['message']['content'].strip()
        found=re.search(r'final_answer\s*:\s*(.*)',raw,re.I|re.S);answer=found.group(1).strip() if found else raw
        if answer.startswith('[') and answer.endswith(']'):answer=answer[1:-1].strip()
        atomic(path,{'id':r['id'],'dataset':r['dataset'],'question':r['question'],'answer':answer,
            'direct_answer_draft':draft,'evidence':r['evidence'],'search':r['search'],'locate':r['locate'],
            'predicted_page_ids':r['predicted_page_ids'],'solve_response':raw,'arm':arm,'family':family,
            'direct_checkpoint_kind':d,'b82_checkpoint_kind':kind,'solver_checkpoint':MODELS[args.bank],
            'solver_adapter':str(ADAPTER) if args.bank=='q3_trained' else None,
            'solver_prompt_sha256':hashlib.sha256(system.encode()).hexdigest(),'max_tokens':192,
            'source_direct':r['source_direct_'+d],'source_evidence':r['source_evidence'],
            'reference_used_by_generation':False,'textual_retrieval':False,
            'generation':{'finish_reason':choice.get('finish_reason'),'usage':value.get('usage',{}),'latency_seconds':time.perf_counter()-start}})
        return {'id':r['id'],'arm':arm,'status':'generated'}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done,result in enumerate(pool.map(one,tasks),1):print(json.dumps({'done':done,'total':len(tasks),**result}),flush=True)


def judge(args):
    from experiments.b83_qwen35_2b_live_router.scripts.judge import SYSTEM,parse_object
    diagnostic={r['question_id']:r for line in (ROOT/'experiments/b104_visdom_reader_2271/data/full2271_diagnostic.jsonl').open() for r in [json.loads(line)]}
    tasks=[(arm,q) for q in sorted(diagnostic) for arm in ARMS if arm!=REUSED]
    tasks=[t for i,t in enumerate(tasks) if i%args.num_shards==args.shard_index]
    pending=set(tasks);complete=0;last_progress=time.monotonic()
    def one(item):
        arm,q=item;dest=record_path(arm,q,'judgments')
        if dest.exists():return
        source=diagnostic[q];candidate=json.loads(record_path(arm,q).read_text())['answer']
        prompt='Candidate type: final_answer\nArm: b116_component_matrix\nQuestion: {}\nReference answer: {}\nCandidate:\n{}'.format(source['question'],source['reference_answer'],candidate)
        payload={'model':'Qwen3.5-27B','messages':[{'role':'system','content':SYSTEM},{'role':'user','content':prompt}],
            'temperature':0,'max_tokens':128,'chat_template_kwargs':{'enable_thinking':False},'response_format':{'type':'json_object'}}
        start=time.perf_counter();value=post(args.endpoint,payload);choice=value['choices'][0];raw=choice['message']['content'].strip()
        atomic(dest,{'arm':arm,'question_id':q,'dataset':source['dataset'],'judge':parse_object(raw),'raw_judge_output':raw,
            'generation':{'model':'Qwen3.5-27B','temperature':0,'thinking':False,'finish_reason':choice.get('finish_reason'),
                'usage':value.get('usage',{}),'latency_seconds':time.perf_counter()-start,
                'prompt_sha256':hashlib.sha256((SYSTEM+prompt).encode()).hexdigest()}})
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        while pending:
            done={item for item in pending if record_path(item[0],item[1],'judgments').exists()}
            pending-=done;complete+=len(done)
            ready=[item for item in sorted(pending) if record_path(item[0],item[1]).exists()][:max(args.workers*4,32)]
            if ready:
                for item in pool.map(one,ready):pass
                pending-=set(ready);complete+=len(ready);last_progress=time.monotonic()
                print(json.dumps({'done':complete,'total':len(tasks),'shard':args.shard_index}),flush=True)
            elif pending:
                if time.monotonic()-last_progress>1200:raise RuntimeError('No ready predictions or judgment progress for 20 minutes')
                print(json.dumps({'waiting_for_predictions':len(pending),'done':complete,'shard':args.shard_index}),flush=True)
                time.sleep(5)
    print('Judge shard complete',args.shard_index,len(tasks),flush=True)


def report(args):
    old={json.loads(line).get('id',json.loads(line).get('question_id')) for line in (ROOT/'experiments/b82_modular_agent/data/complete1514.jsonl').open()}
    output={'questions':2271,'status':'complete','arms':{}}
    all_judgments={}
    for arm in ARMS:
        predictions=list((EXP/'evaluation'/arm/'records').glob('*.json'))
        judgments=[json.loads(p.read_text()) for p in (EXP/'evaluation'/arm/'judgments').glob('*.json')]
        all_judgments[arm]={r['question_id']:r for r in judgments}
        if len(predictions)!=2271 or len(judgments)!=2271:output['status']='incomplete'
        data={'predictions':len(predictions),'judgments':len(judgments),'scopes':{}}
        for scope,values in [('full2271',judgments),('original1514',[r for r in judgments if r['question_id'] in old]),('new757',[r for r in judgments if r['question_id'] not in old])]:
            data['scopes'][scope]={'n':len(values)}
            for k in METRICS:
                count=sum(r['judge'][k] for r in values);data['scopes'][scope][k]={'count':count,'percent':round(100*count/len(values),2) if values else None}
        data['by_dataset']={}
        for dataset in sorted({r['dataset'] for r in judgments}):
            values=[r for r in judgments if r['dataset']==dataset]
            data['by_dataset'][dataset]={'n':len(values)}
            for k in METRICS:
                count=sum(r['judge'][k] for r in values);data['by_dataset'][dataset][k]={'count':count,'percent':round(100*count/len(values),2)}
        generations=[]
        for p in predictions:
            row=json.loads(p.read_text());g=row.get('generation',{})
            generations.append(g.get('simple_preserving_solve',g))
        data['final_solver_generation']={'finish_reasons':dict(Counter(g.get('finish_reason','unknown') for g in generations)),
            'mean_completion_tokens':sum(g.get('usage',{}).get('completion_tokens',0) for g in generations)/len(generations) if generations else None}
        output['arms'][arm]=data
    if output['status']=='complete':
        for arm,values in all_judgments.items():
            family=arm.split('_')[0];base=all_judgments[family+'_direct_base_b82_base']
            output['arms'][arm]['vs_same_family_base_base']={}
            for k in METRICS:
                repairs=sum(values[q]['judge'][k] and not base[q]['judge'][k] for q in base)
                harms=sum(base[q]['judge'][k] and not values[q]['judge'][k] for q in base)
                output['arms'][arm]['vs_same_family_base_base'][k]={'repairs':repairs,'harms':harms,'net':repairs-harms}
    atomic(EXP/'RESULTS.json',output)
    print(json.dumps(output,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','generate','judge','report']);p.add_argument('--bank',choices=list(SOURCES));p.add_argument('--endpoint');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='generate':generate(a)
    elif a.action=='judge':judge(a)
    else:report(a)
