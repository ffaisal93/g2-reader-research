"""Anonymous offline correctness and source-support labels; no test model answers."""
import argparse, concurrent.futures, hashlib, importlib.util, json, time
from systems.b156_native_source_clean_policy.reserve import ROOT, HERE
from systems.b156_native_source_clean_policy.native import read, atomic, write
from systems.b156_native_source_clean_policy.policy import SOURCE_SPAN_SYSTEM,SPAN_VERIFY_SYSTEM,source_span_user,extract_source_spans,span_verify_user
from systems.b138_state_aware_cascade.canonical import key

KEYS=['correct','factually_correct','complete']

def source_check(mod,endpoint,row):
    def request(system,prompt,cap):
        payload=mod.post(endpoint,dict(model='Qwen3.5-27B',messages=[dict(role='system',content=system),dict(role='user',content=prompt)],temperature=0,max_tokens=cap,chat_template_kwargs=dict(enable_thinking=False),response_format=dict(type='json_object')))
        choice=payload['choices'][0];raw=(choice['message'].get('content') or '').strip()
        try:
            value=json.JSONDecoder().raw_decode(raw[raw.index('{'):])[0]
            assert isinstance(value,dict) and isinstance(value.get('supported'),bool)
            parsed=True
        except (ValueError,AssertionError,TypeError):value={};parsed=False
        return dict(teacher=value,raw=raw,valid_json=parsed,finish_reason=choice.get('finish_reason'),usage=payload.get('usage'))
    selected=request(SOURCE_SPAN_SYSTEM,source_span_user(row),512)
    excerpts,valid=extract_source_spans(selected['teacher'],row['policy_chunks'])
    verified=None
    if selected['valid_json'] and selected['finish_reason']=='stop' and valid:
        verified=request(SPAN_VERIFY_SYSTEM,span_verify_user(row,excerpts),256)
    accepted=bool(verified and verified['valid_json'] and verified['finish_reason']=='stop' and verified['teacher']['supported'])
    return dict(uid=row['uid'],supported=accepted,source_selection=selected,source_excerpts=excerpts,
        exact_quotes_verified=valid,quotes_copied_by_code_not_generated=True,excerpt_only_support_check=verified,
        annotation_format='source_line_spans_v2',all_requested_items_and_bindings_required=True,
        invalid_or_unfinished_source_check_defaults_to_continue=not accepted and (not selected['valid_json'] or selected['finish_reason']!='stop' or selected['teacher'].get('supported') is True and (not valid or not verified or not verified['valid_json'] or verified['finish_reason']!='stop')))

def prepare(partial=False,tag=''):
    primary={};support={};mapping={}
    for split in ['fit','calibration']:
        gold={r['question_id']:r for r in read(HERE/'splits'/split/'diagnostic.jsonl')}
        generated={r['id']:r for r in read(HERE/'splits'/split/'generation.jsonl')}
        for family in ['q3','q35','gemma4_e4b']:
            banks=['prefix']+(['prefix_text'] if family!='q35' else [])
            for bank in banks:
                paths=sorted((HERE/bank/split/family).glob('*.json'))
                if not partial:assert len(paths)==len(gold),(split,family,bank,len(paths),len(gold))
                for p in paths:
                    r=json.loads(p.read_text());uid=key(r['id'],r['draft'])
                    source=gold[r['id']];assert source['question']==r['question']
                    primary[uid]=dict(uid=uid,id=r['id'],question=r['question'],draft=r['draft'],reference=source['reference_answer'])
                    source_key='original_chunks' if r['prefix']=='text' else 'policy_chunks'
                    chunks=generated[r['id']][source_key]
                    sid=hashlib.sha256(json.dumps([r['id'],r['draft'],chunks],sort_keys=True).encode()).hexdigest()
                    support[sid]=dict(uid=sid,primary_uid=uid,id=r['id'],question=r['question'],draft=r['draft'],policy_chunks=chunks)
                    mapping[split+'::'+family+'::'+r['prefix']+'::'+r['id']]=dict(primary=uid,support=sid,prefix_record=str(p),policy_source=source_key)
    write(HERE/'teacher'/('primary_inputs'+tag+'.jsonl'),sorted(primary.values(),key=lambda r:r['uid']))
    write(HERE/'teacher'/('support_inputs'+tag+'.jsonl'),sorted(support.values(),key=lambda r:r['uid']))
    atomic(HERE/'teacher'/('MAP'+tag+'.json'),mapping)
    atomic(HERE/'teacher'/('INPUT_AUDIT'+tag+'.json'),dict(primary=len(primary),source_support=len(support),
        available_prefix_prefetch_only=partial,no_model_or_source_selection_using_teacher_outcomes=True,
        anonymous=True, primary_exact_deduplication=True, support_context_exact_deduplication=True,
        confirmation_answers_included=False, reference_only_in_primary_grader=True,
        source_checker_sees_no_reference=True, family_identity_in_teacher_prompts=False))

def judge(args):
    spec=importlib.util.spec_from_file_location('native_primary_judge',ROOT/'experiments/b83_qwen35_2b_live_router/scripts/judge.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    rows=read(HERE/'teacher'/('primary_inputs'+args.input_tag+'.jsonl'))[args.shard_index::args.num_shards]
    if args.span_preflight:
        example=json.loads((HERE/'teacher/SOURCE_SPAN_PREFLIGHT_INPUT.json').read_text())
        positive=source_check(mod,args.endpoint,example['positive']);negative=source_check(mod,args.endpoint,example['negative'])
        atomic(HERE/'teacher/span_preflight'/('shard'+str(args.shard_index)+'.json'),dict(positive=positive,negative=negative,diagnostic_only_not_added_to_training=True))
        assert positive['supported'] is True and negative['supported'] is False,'Source-span annotation preflight failed; inspect before bulk labeling'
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
    supports=[r for r in read(HERE/'teacher'/('support_inputs'+args.input_tag+'.jsonl')) if r['primary_uid'] in uids]
    def support(r):
        dest=HERE/'teacher/support'/(r['uid']+'.json')
        if dest.exists():return
        # Optional allocation guard: leave unfinished work absent for resumption,
        # never turn an approaching walltime limit into a negative source label.
        if time.time()>=getattr(args,'source_deadline',float('inf')):return
        grade=json.loads((HERE/'teacher/primary'/(r['primary_uid']+'.json')).read_text())['judge']
        if not all(grade[k] for k in KEYS):
            return atomic(dest,dict(uid=r['uid'],supported=False,source_call_skipped='Primary candidate not fully correct, factual and complete'))
        atomic(dest,source_check(mod,args.endpoint,r))
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:list(pool.map(support,supports))

def dataset():
    mapping=json.loads((HERE/'teacher/MAP.json').read_text());fit={};cal={f:[] for f in ['q3','q35','gemma4_e4b']}
    generated={split:{r['id']:r for r in read(HERE/'splits'/split/'generation.jsonl')} for split in ['fit','calibration']}
    counts={}
    for name,m in mapping.items():
        split,family,prefix,_=name.split('::',3);r=json.loads(__import__('pathlib').Path(m['prefix_record']).read_text())
        grade=json.loads((HERE/'teacher/primary'/(m['primary']+'.json')).read_text())['judge']
        support=json.loads((HERE/'teacher/support'/(m['support']+'.json')).read_text())
        chunks=generated[split][r['id']][m['policy_source']]
        assert hashlib.sha256(json.dumps([r['id'],r['draft'],chunks],sort_keys=True).encode()).hexdigest()==m['support']
        target='A' if r['draft'].strip() and all(grade[k] for k in KEYS) and support['supported'] else 'B'
        v=dict(id=m['support'],question_id=r['id'],source_group_id=r['source_group_id'],cascade_split=split,
            stratum=r['stratum'],prefix=prefix,
            prefix_wall_seconds=r['generation']['wall_seconds'],prefix_gpu_seconds=r['generation']['generation_gpu_seconds'],
            question=r['question'],draft=r['draft'],policy_chunks=chunks,target=target,
            primary_score=[int(grade[k]) for k in KEYS],source_supported=bool(support['supported']))
        if split=='fit':
            if v['draft'].strip():
                if v['id'] in fit:assert fit[v['id']]['target']==target
                fit[v['id']]=v
        else:
            v['id']=prefix+'::'+r['id'];cal[family].append(v)
    pooled=sorted(fit.values(),key=lambda r:r['id'])
    write(HERE/'data/fit.jsonl',pooled)
    for family,rows in cal.items():write(HERE/'data'/(family+'_calibration.jsonl'),rows)
    atomic(HERE/'data/AUDIT.json',dict(pooled_fit_examples=len(pooled),
        fit_class_counts={t:sum(r['target']==t for r in pooled) for t in ['A','B']},
        fit_stratum_counts={s:{t:sum(r['target']==t and r['stratum']==s for r in pooled) for t in ['A','B']} for s in ['prose','figure_or_table']},
        calibration_candidate_examples={k:len(v) for k,v in cal.items()},calibration_unique_questions={k:len({r['question_id'] for r in v}) for k,v in cal.items()},
        same_pooled_fit_for_all_policy_families=True,
        trained_on_new_native_questions_only=True, old_failed_confirmation_used=False,
        labels='KEEP iff primary all3 correct AND selected source ranges are copied verbatim by code AND a separate excerpt-only check supports every important claim and requested part; CONTINUE otherwise',
        reference_answers_full_solver_answers_and_family_identity_in_classifier_input=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','dataset']);p.add_argument('--endpoint',default='http://127.0.0.1:8000/v1/chat/completions');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);p.add_argument('--input-tag',default='');p.add_argument('--partial',action='store_true');p.add_argument('--span-preflight',action='store_true');a=p.parse_args()
    if a.phase=='prepare':prepare(a.partial,a.input_tag)
    elif a.phase=='judge':judge(a)
    else:dataset()
