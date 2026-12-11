"""Anonymous offline correctness and source-support labels; no test model answers."""
import argparse, concurrent.futures, hashlib, importlib.util, json, time
from systems.b155_native_early_policy.reserve import ROOT, HERE
from systems.b155_native_early_policy.native import read, atomic, write
from systems.b155_native_early_policy.policy import SUPPORT_SYSTEM, user, valid_support
from systems.b138_state_aware_cascade.canonical import key

KEYS=['correct','factually_correct','complete']

def prepare():
    primary={};support={};mapping={}
    for split in ['fit','calibration']:
        gold={r['question_id']:r for r in read(HERE/'splits'/split/'diagnostic.jsonl')}
        for family in ['q3','q35','gemma4_e4b']:
            paths=sorted((HERE/'prefix'/split/family).glob('*.json'))
            assert len(paths)==len(gold),(split,family,len(paths),len(gold))
            for p in paths:
                r=json.loads(p.read_text());uid=key(r['id'],r['draft'])
                source=gold[r['id']];assert source['question']==r['question']
                primary[uid]=dict(uid=uid,id=r['id'],question=r['question'],draft=r['draft'],reference=source['reference_answer'])
                sid=hashlib.sha256(json.dumps([r['id'],r['draft'],r['policy_chunks']],sort_keys=True).encode()).hexdigest()
                support[sid]=dict(uid=sid,primary_uid=uid,id=r['id'],question=r['question'],draft=r['draft'],policy_chunks=r['policy_chunks'])
                mapping[split+'::'+family+'::'+r['id']]=dict(primary=uid,support=sid,prefix_record=str(p))
    write(HERE/'teacher/primary_inputs.jsonl',sorted(primary.values(),key=lambda r:r['uid']))
    write(HERE/'teacher/support_inputs.jsonl',sorted(support.values(),key=lambda r:r['uid']))
    atomic(HERE/'teacher/MAP.json',mapping)
    atomic(HERE/'teacher/INPUT_AUDIT.json',dict(primary=len(primary),source_support=len(support),
        anonymous=True, primary_exact_deduplication=True, support_context_exact_deduplication=True,
        confirmation_answers_included=False, reference_only_in_primary_grader=True,
        source_checker_sees_no_reference=True, family_identity_in_teacher_prompts=False))

def judge(args):
    spec=importlib.util.spec_from_file_location('native_primary_judge',ROOT/'experiments/b83_qwen35_2b_live_router/scripts/judge.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    rows=read(HERE/'teacher/primary_inputs.jsonl')[args.shard_index::args.num_shards]
    def primary(r):
        dest=HERE/'teacher/primary'/(r['uid']+'.json')
        if dest.exists():return
        if not r['draft'].strip():
            return atomic(dest,dict(uid=r['uid'],judge={**{k:False for k in KEYS},'rationale':'Empty candidate.'},deterministic_empty=True))
        prompt='Candidate type: final_answer\nQuestion: '+r['question']+'\nReference answer: '+r['reference']+'\nCandidate:\n'+r['draft']
        tick=time.perf_counter();payload=mod.post(args.endpoint,dict(model='Qwen3.5-27B',
            messages=[dict(role='system',content=mod.SYSTEM),dict(role='user',content=prompt)],
            temperature=0,max_tokens=128,chat_template_kwargs=dict(enable_thinking=False),response_format=dict(type='json_object')))
        c=payload['choices'][0];raw=c['message']['content'].strip()
        atomic(dest,dict(uid=r['uid'],judge=mod.parse_object(raw),raw=raw,usage=payload.get('usage'),
            finish_reason=c.get('finish_reason'),wall_seconds=time.perf_counter()-tick,
            prompt_sha256=hashlib.sha256((mod.SYSTEM+prompt).encode()).hexdigest()))
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:list(pool.map(primary,rows))
    # Same shard owns primary UIDs, so all its source checks can start without
    # waiting for another job. Failed primary drafts are B without source calls.
    uids={r['uid'] for r in rows}
    supports=[r for r in read(HERE/'teacher/support_inputs.jsonl') if r['primary_uid'] in uids]
    def support(r):
        dest=HERE/'teacher/support'/(r['uid']+'.json')
        if dest.exists():return
        grade=json.loads((HERE/'teacher/primary'/(r['primary_uid']+'.json')).read_text())['judge']
        if not all(grade[k] for k in KEYS):
            return atomic(dest,dict(uid=r['uid'],supported=False,source_call_skipped='Primary candidate not fully correct, factual and complete'))
        prompt=user(r);payload=mod.post(args.endpoint,dict(model='Qwen3.5-27B',
            messages=[dict(role='system',content=SUPPORT_SYSTEM),dict(role='user',content=prompt)],
            temperature=0,max_tokens=512,chat_template_kwargs=dict(enable_thinking=False),response_format=dict(type='json_object')))
        c=payload['choices'][0];raw=c['message']['content'].strip()
        try:
            obj=json.JSONDecoder().raw_decode(raw[raw.index('{'):])[0]
            assert isinstance(obj.get('supported'),bool)
            parsed=True
        except (ValueError,AssertionError,TypeError):obj={};parsed=False
        accepted=valid_support(obj,r['policy_chunks'])
        atomic(dest,dict(uid=r['uid'],supported=accepted,teacher=obj,valid_json=parsed,raw=raw,
            exact_quotes_verified=accepted,usage=payload.get('usage'),finish_reason=c.get('finish_reason'),
            invalid_or_unfinished_source_check_defaults_to_continue=not parsed))
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:list(pool.map(support,supports))

def dataset():
    mapping=json.loads((HERE/'teacher/MAP.json').read_text());fit={};cal={f:[] for f in ['q3','q35','gemma4_e4b']}
    counts={}
    for name,m in mapping.items():
        split,family,_=name.split('::',2);r=json.loads(__import__('pathlib').Path(m['prefix_record']).read_text())
        grade=json.loads((HERE/'teacher/primary'/(m['primary']+'.json')).read_text())['judge']
        support=json.loads((HERE/'teacher/support'/(m['support']+'.json')).read_text())
        target='A' if r['draft'].strip() and all(grade[k] for k in KEYS) and support['supported'] else 'B'
        v=dict(id=m['support'],question_id=r['id'],source_group_id=r['source_group_id'],cascade_split=split,
            stratum=r['stratum'],
            question=r['question'],draft=r['draft'],policy_chunks=r['policy_chunks'],target=target,
            primary_score=[int(grade[k]) for k in KEYS],source_supported=bool(support['supported']))
        if split=='fit':
            if v['draft'].strip():
                if v['id'] in fit:assert fit[v['id']]['target']==target
                fit[v['id']]=v
        else:cal[family].append(v)
    pooled=sorted(fit.values(),key=lambda r:r['id'])
    write(HERE/'data/fit.jsonl',pooled)
    for family,rows in cal.items():write(HERE/'data'/(family+'_calibration.jsonl'),rows)
    atomic(HERE/'data/AUDIT.json',dict(pooled_fit_examples=len(pooled),
        fit_class_counts={t:sum(r['target']==t for r in pooled) for t in ['A','B']},
        fit_stratum_counts={s:{t:sum(r['target']==t and r['stratum']==s for r in pooled) for t in ['A','B']} for s in ['prose','figure_or_table']},
        calibration_questions={k:len(v) for k,v in cal.items()},
        same_pooled_fit_for_all_policy_families=True,
        trained_on_new_native_questions_only=True, old_failed_confirmation_used=False,
        labels='KEEP iff reference-based all3 correct AND exact-cited raw-source support; CONTINUE otherwise',
        reference_answers_full_solver_answers_and_family_identity_in_classifier_input=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','dataset']);p.add_argument('--endpoint',default='http://127.0.0.1:8000/v1/chat/completions');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);a=p.parse_args()
    if a.phase=='prepare':prepare()
    elif a.phase=='judge':judge(a)
    else:dataset()
