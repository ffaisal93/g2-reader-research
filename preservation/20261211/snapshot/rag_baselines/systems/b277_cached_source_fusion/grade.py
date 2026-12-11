"""Keep original primary judgments separate from paired source audits."""
import argparse, concurrent.futures, hashlib, importlib.util, json, os
from types import SimpleNamespace
import numpy as np
from systems.b277_cached_source_fusion.run import HERE, DATA, FAMILIES, selected_rows
from systems.b156_native_source_clean_policy.native import ROOT, read, write, atomic
from systems.b138_state_aware_cascade.canonical import key
from systems.b263_source_checked_recovery.run import SYSTEM, content
from systems.b269_teacher_correction_coverage.source_validation import candidate_validity

def prepare():
    requests={};mapping={};sources=[]
    for r in selected_rows():
        name=hashlib.sha256(r['id'].encode()).hexdigest()+'.json'
        for family in FAMILIES:
            record=json.loads((HERE/'records'/family/name).read_text());texts={a:record[a]['answer'] for a in ['source_cached','answer_only']}
            for arm in ['joint_neutral','text_neutral']:texts[arm]=json.loads((DATA/'records'/family/arm/name).read_text())['generation']['answer']
            for arm,text in texts.items():
                uid=key(r['id'],text);requests[uid]=dict(uid=uid,id=r['id'],question=r['question'],draft=text,reference=r['reference']);mapping[family+'::'+arm+'::'+r['id']]=uid
            candidates=[dict(id=chr(65+i),text=t) for i,t in enumerate(sorted(set(texts.values()),key=lambda t:hashlib.sha256(t.encode()).hexdigest()))]
            source=dict(id=r['id'],family=family,question=r['question'],reference=r['reference'],candidate_pages=r['candidate_pages'],policy_chunks=r['policy_chunks'],candidates=candidates);source['uid']=hashlib.sha256(json.dumps([SYSTEM,source],sort_keys=True).encode()).hexdigest();sources.append(source)
    for uid in requests:
        old=DATA/'teacher/primary'/(uid+'.json');dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        if old.exists() and not dest.exists():os.link(old,dest)
    write(HERE/'teacher/primary_inputs.jsonl',list(requests.values()));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/MAP.json',mapping);write(HERE/'teacher/source_inputs.jsonl',sources);atomic(HERE/'teacher/PREPARATION.json',dict(primary_unique=len(requests),source_pairs=len(sources),no_primary_rubric_changes=True,training_only=True))

def judge(args):
    import systems.b156_native_source_clean_policy.teacher as primary
    primary.HERE=HERE;primary.judge(SimpleNamespace(endpoint='http://127.0.0.1:8000/v1/chat/completions',shard_index=args.shard_index,num_shards=args.num_shards,input_tag='',span_preflight=False))
    spec=importlib.util.spec_from_file_location('source_judge277',ROOT/'experiments/b83_qwen35_2b_live_router/scripts/judge.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    def one(r):
        dest=HERE/'teacher/source'/(r['uid']+'.json')
        if dest.exists():return
        payload=mod.post('http://127.0.0.1:8000/v1/chat/completions',dict(model='Qwen3.5-27B',messages=[dict(role='system',content=SYSTEM),dict(role='user',content=content(r))],temperature=0,max_tokens=768,chat_template_kwargs=dict(enable_thinking=False),response_format=dict(type='json_object')));choice=payload['choices'][0];raw=choice['message']['content']
        try:parsed=json.loads(raw)
        except (TypeError,json.JSONDecodeError):parsed={}
        source_ids={p['id'] for p in r['candidate_pages']}|{c['chunk_id'] for c in r['policy_chunks']};valid=candidate_validity(parsed,choice['finish_reason'],r['candidates'],source_ids);atomic(dest,dict(uid=r['uid'],teacher=parsed,annotation_validity=valid,raw=raw,finish_reason=choice['finish_reason'],teacher_not_human_gold=True))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(one,read(HERE/'teacher/source_inputs.jsonl')[args.shard_index::args.num_shards]))

def report():
    mapping=json.loads((HERE/'teacher/MAP.json').read_text());rows=selected_rows();result={}
    for family in FAMILIES:
        result[family]={}
        for arm in ['joint_neutral','text_neutral','source_cached','answer_only']:
            values=np.asarray([[int(json.loads((HERE/'teacher/primary'/(mapping[family+'::'+arm+'::'+r['id']]+'.json')).read_text())['judge'][k]) for k in ['correct','factually_correct','complete']] for r in rows]);result[family][arm]=dict(percent=(100*values.mean(0)).tolist(),counts=values.sum(0).tolist())
    atomic(HERE/'RESULTS.json',dict(models=result,questions=8,balanced_4prose_4figure=True,fit_diagnostic_only=True,no_policy_or_warm_serving_claim=True,primary_and_source_judgments_separate=True,source_audit_records='teacher/source',teacher_not_human_gold=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=4);args=p.parse_args();judge(args) if args.phase=='judge' else globals()[args.phase]()
