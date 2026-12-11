"""Anonymous actual TRAIN outcomes with the unchanged primary rubric."""
import argparse,concurrent.futures,hashlib,importlib.util,json,os,time
from types import SimpleNamespace
import numpy as np
from systems.b283_human_chart_expert_rollouts.run import HERE,FAMILIES
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b138_state_aware_cascade.canonical import key

def prepare():
    gold={r['question_id']:r for r in read(HERE/'DIAGNOSTIC.jsonl')};requests={};mapping={}
    for family in FAMILIES:
        values=[json.loads(p.read_text()) for p in (HERE/'records'/family).glob('*.json')];assert len(values)==128 and all(v['complete'] for v in values)
        for value in values:
            r=gold[value['id']]
            for arm,v in value['arms'].items():
                uid=key(value['id'],v['answer']);mapping[family+'::'+arm+'::'+value['id']]=uid;requests[uid]=dict(uid=uid,id=value['id'],question=r['question'],draft=v['answer'],reference=r['reference_answer'])
    write(HERE/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(unique=len(requests),same_frozen_primary_rubric=True,training_data_only=True))

def judge(args):
    import systems.b156_native_source_clean_policy.teacher as primary
    primary.HERE=HERE;primary.judge(SimpleNamespace(endpoint='http://127.0.0.1:8000/v1/chat/completions',shard_index=args.shard_index,num_shards=args.num_shards,input_tag='',span_preflight=False))

def stream_warm(args):
    """Reuse a stateless offline judge after its frozen-policy grades finish.

    Ownership is by source-question index so late reader arrivals never move an
    existing UID between concurrent writers. Future fallback jobs start only
    after all parent servers have exited.
    """
    if not (HERE/'INPUTS.jsonl').exists():return
    spec=importlib.util.spec_from_file_location('chart_stream_judge283',ROOT/'experiments/b83_qwen35_2b_live_router/scripts/judge.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);rows=read(HERE/'INPUTS.jsonl')[args.shard_index::args.num_shards];gold={r['question_id']:r for r in read(HERE/'DIAGNOSTIC.jsonl')};count=0
    def one(r):
        nonlocal count
        dest=HERE/'teacher/primary'/(r['uid']+'.json')
        if dest.exists():return
        if not r['draft'].strip():atomic(dest,dict(uid=r['uid'],judge=dict(correct=False,factually_correct=False,complete=False,rationale='Empty candidate.'),deterministic_empty=True));return
        prompt='Candidate type: final_answer\nQuestion: '+r['question']+'\nReference answer: '+r['reference']+'\nCandidate:\n'+r['draft'];payload=mod.post('http://127.0.0.1:8000/v1/chat/completions',dict(model='Qwen3.5-27B',messages=[dict(role='system',content=mod.SYSTEM),dict(role='user',content=prompt)],temperature=0,max_tokens=128,chat_template_kwargs=dict(enable_thinking=False),response_format=dict(type='json_object')));choice=payload['choices'][0];raw=choice['message']['content'].strip();atomic(dest,dict(uid=r['uid'],judge=mod.parse_object(raw),raw=raw,usage=payload.get('usage'),finish_reason=choice.get('finish_reason'),prompt_sha256=hashlib.sha256((mod.SYSTEM+prompt).encode()).hexdigest(),warm_offline_judge_reused=True));count+=1
    while time.time()<float(os.environ.get('SLURM_JOB_END_TIME','inf'))-60:
        requests={};complete=True
        for r in rows:
            for family in FAMILIES:
                p=HERE/'records'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')
                if not p.exists():complete=False;continue
                value=json.loads(p.read_text());complete=complete and value.get('complete',False)
                for arm,v in value['arms'].items():
                    uid=key(r['id'],v['answer'])
                    if not (HERE/'teacher/primary'/(uid+'.json')).exists():requests[uid]=dict(uid=uid,question=r['question'],reference=gold[r['id']]['reference_answer'],draft=v['answer'])
        if requests:
            with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:list(pool.map(one,requests.values()))
        if complete:break
        time.sleep(3)
    atomic(HERE/'teacher'/('WARM_STREAM_'+str(args.shard_index)+'.json'),dict(new_labels=count,parent_job=os.environ.get('SLURM_JOB_ID'),source_question_shard=args.shard_index,num_shards=args.num_shards,unchanged_frozen_rubric=True,reader_or_policy_weights_not_updated=True))

def report():
    mapping=json.loads((HERE/'teacher/MAP.json').read_text());rows=read(HERE/'INPUTS.jsonl');result={}
    for family in FAMILIES:
        result[family]={}
        for arm in ['visual','text','joint']:
            values=np.asarray([[int(json.loads((HERE/'teacher/primary'/(mapping[family+'::'+arm+'::'+r['id']]+'.json')).read_text())['judge'][k]) for k in ['correct','factually_correct','complete']] for r in rows]);result[family][arm]=dict(percent=(100*values.mean(0)).tolist(),counts=values.sum(0).tolist())
    atomic(HERE/'RESULTS.json',dict(models=result,training_rollout_coverage_only=True,known_region_chart_curriculum=True,not_a_retrieval_benchmark_or_evaluation_result=True,no_new_controller_fitted_yet=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=4);args=p.parse_args();judge(args) if args.phase=='judge' else globals()[args.phase]()
