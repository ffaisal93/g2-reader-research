"""Source-aware FIT annotation with adversarial-reference preflight.

Reuses B263's image/text adjudication and B269's per-candidate validity checks.
Invalid, ambiguous or unfinished judgments remain unknown, never negatives.
"""
import argparse,concurrent.futures,hashlib,importlib.util,json,os,time
from pathlib import Path
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b296_actual_expert_training.collect import HERE
from systems.b263_source_checked_recovery.run import SYSTEM as ORIGINAL_SYSTEM,content
from systems.b269_teacher_correction_coverage.source_validation import candidate_validity
SYSTEM=ORIGINAL_SYSTEM+' The reference may itself contain an error: trust precise visible source bindings when they contradict it. correct:true requires both factually_correct:true and complete:true. Completeness checks coverage of all requested parts separately from factual accuracy. For each false factual candidate, give at most one exact erroneous span of at most12 words with its source_id. Keep output compact; no free-form explanation.'

def uid(r):
    clean={k:r[k] for k in ['question','reference','candidate_pages','policy_chunks','candidates']}
    return hashlib.sha256(json.dumps([SYSTEM,clean],sort_keys=True).encode()).hexdigest()

def prepare():
    rows={r['id']:r for r in read(HERE/'INPUTS.jsonl')};gold={r['question_id']:r for r in read(HERE/'DIAGNOSTIC.jsonl')};requests={};mapping={}
    for family in ['q3','q35','gemma4_e4b']:
        for p in (HERE/'records'/family).glob('*.json'):
            v=json.loads(p.read_text())
            if not v.get('complete'):continue
            row=rows[v['id']];g=gold[v['id']];assert g['question']==row['question']
            texts=sorted({t for t in v['answers'].values() if t.strip()},key=lambda t:hashlib.sha256(t.encode()).hexdigest())
            r=dict(id=row['id'],question=row['question'],reference=g['reference_answer'],candidate_pages=row['candidate_pages'],policy_chunks=row['policy_chunks'],candidates=[dict(id=chr(65+i),text=t) for i,t in enumerate(texts)])
            r['uid']=uid(r);requests[r['uid']]=r;bytext={x['text']:x['id'] for x in r['candidates']}
            mapping[family+'::'+row['id']]=dict(uid=r['uid'],arms={a:bytext.get(t) for a,t in v['answers'].items()},empty_arms=[a for a,t in v['answers'].items() if not t.strip()])
    write(HERE/'teacher/source_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));atomic(HERE/'teacher/SOURCE_MAP.json',mapping)
    atomic(HERE/'teacher/SOURCE_PREPARATION.json',dict(unique_requests=len(requests),actual_actor_groups=len(mapping),expected_groups=705,fitting_questions_only=True,no_model_or_actor_identity_in_prompt=True,known_reference_not_independent_evidence=True,invalid_or_unreadable_not_negative=True,empty_answers_are_deterministic_failures_not_teacher_requests=True,main_evaluation_grader_unchanged=True,teacher_not_human_gold=True))

def make_preflight():
    fixture=[]
    cases=[dict(id='beam_binding_fit_diagnostic',question='What is the MNIST PSNR for Beam Search in Table3?',reference='23.74 +/-6.55 dB',path=ROOT/'experiments/b156_native_source_clean_policy/assets/all/2301.08562/page_0005.png',positive='Beam Search has MNIST PSNR 16.96 +/-5.78 dB.',negative='Beam Search has MNIST PSNR 23.74 +/-6.55 dB.'),dict(id='human_train_income_binding',question='Which year has the highest average monthly household income?',reference='2020',path=ROOT/'experiments/b270_human_chart_training/images/two_col_5396.png',positive='2019 has the highest average monthly household income, 4115 Singapore dollars.',negative='2020 has the highest average monthly household income, 4115 Singapore dollars.')]
    for case in cases:
        assert case['path'].exists()
        for reverse in [False,True]:
            texts=[case['positive'],case['negative']]
            if reverse:texts.reverse()
            r=dict(id=case['id']+('/BA' if reverse else '/AB'),question=case['question'],reference=case['reference'],candidate_pages=[dict(id='image_1',path=str(case['path']),sha256=hashlib.sha256(case['path'].read_bytes()).hexdigest())],policy_chunks=[],candidates=[dict(id=chr(65+i),text=t) for i,t in enumerate(texts)])
            r['uid']=uid(r);r['expected']={v['id']:v['text']==case['positive'] for v in r['candidates']};fixture.append(r)
    write(HERE/'teacher/SOURCE_PREFLIGHT.jsonl',fixture)
    atomic(HERE/'teacher/PREFLIGHT_PROTOCOL.json',dict(diagnostic_only=True,not_training_examples=True,wrong_reference_deliberate=True,both_candidate_orders=True,source_manually_checked='Table3 BeamSearch MNIST PSNR16.96±5.78 vs Topk16 23.74±6.55. Human TRAIN chart2019=4115,2020=4022.',student_weight_updates=False))

def module():
    spec=importlib.util.spec_from_file_location('actual_expert_source_teacher',ROOT/'experiments/b83_qwen35_2b_live_router/scripts/judge.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def request(m,endpoint,r):
    payload=m.post(endpoint,dict(model='Qwen3.5-27B',messages=[dict(role='system',content=SYSTEM),dict(role='user',content=content(r))],temperature=0,max_tokens=512,chat_template_kwargs=dict(enable_thinking=False),response_format=dict(type='json_object')));choice=payload['choices'][0];raw=choice['message']['content']
    try:parsed=json.loads(raw)
    except (TypeError,json.JSONDecodeError):parsed={}
    valid=candidate_validity(parsed,choice['finish_reason'],r['candidates'],{p['id'] for p in r['candidate_pages']}|{c['chunk_id'] for c in r['policy_chunks']})
    labels=parsed.get('candidates',[]) if isinstance(parsed,dict) else []
    for label in labels if isinstance(labels,list) else []:
        if isinstance(label,dict) and label.get('id') in valid and label.get('correct') and (label.get('factually_correct') is not True or label.get('complete') is not True):valid[label['id']]=False
    return dict(uid=r['uid'],teacher=parsed,annotation_validity=valid,raw=raw,finish_reason=choice['finish_reason'],usage=payload.get('usage'),teacher_not_human_gold=True)

def preflight(a):
    m=module();passed=True
    for r in read(HERE/'teacher/SOURCE_PREFLIGHT.jsonl'):
        v=request(m,a.endpoint,r);values=v['teacher'].get('candidates',[]);labels={x['id']:x for x in values if isinstance(x,dict) and 'id' in x} if isinstance(values,list) else {}
        ok=all(v['annotation_validity'].get(k) and labels.get(k,{}).get('label_valid') is True and labels[k].get('correct') is expected and labels[k].get('factually_correct') is expected for k,expected in r['expected'].items());v['passed']=bool(ok);atomic(HERE/'teacher/preflight'/(r['uid']+'.json'),v);passed=passed and ok
    atomic(HERE/'teacher/SOURCE_PREFLIGHT_RESULT.json',dict(passed=bool(passed),system_sha256=hashlib.sha256(SYSTEM.encode()).hexdigest(),fixture_sha256=hashlib.sha256((HERE/'teacher/SOURCE_PREFLIGHT.jsonl').read_bytes()).hexdigest(),both_orders_and_both_source_types=True,adversarial_wrong_references=True,no_fixture_weight_updates=True));assert passed,'Source-auditor preflight failed; inspect before annotating training data.'

def judge(a):
    guard=json.loads((HERE/'teacher/SOURCE_PREFLIGHT_RESULT.json').read_text())
    assert guard['passed'] and guard['system_sha256']==hashlib.sha256(SYSTEM.encode()).hexdigest() and guard['fixture_sha256']==hashlib.sha256((HERE/'teacher/SOURCE_PREFLIGHT.jsonl').read_bytes()).hexdigest(), 'Source-auditor preflight must match this exact rubric and fixture.'
    m=module();rows=[r for r in read(HERE/'teacher/source_inputs.jsonl') if int(hashlib.sha256(r['id'].encode()).hexdigest(),16)%a.num_shards==a.shard_index]
    def one(r):
        p=HERE/'teacher/source'/(r['uid']+'.json')
        if p.exists() or time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-75:return
        atomic(p,request(m,a.endpoint,r))
    # The offline service is explicitly provisioned for32 sequences. Expose
    # that concurrency on future allocations rather than leaving24 slots idle.
    # This changes annotation scheduling only, not prompts, caps or validity.
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:list(pool.map(one,rows))


def pipeline(a):
    make_preflight()
    if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-120:
        atomic(HERE/'teacher/DEADLINE_DEFERRED.json',dict(unknown_not_failed=True,no_negative_labels_written=True));return
    preflight(a);prepare();judge(a)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','make_preflight','preflight','judge','pipeline']);p.add_argument('--endpoint',default='http://127.0.0.1:8000/v1/chat/completions');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=2);a=p.parse_args();globals()[a.phase](a) if a.phase in ['judge','preflight','pipeline'] else globals()[a.phase]()
