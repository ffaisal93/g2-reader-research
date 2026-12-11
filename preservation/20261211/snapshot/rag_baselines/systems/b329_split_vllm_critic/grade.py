"""Offline anonymous quality labels; references never enter deployment."""
import argparse
import hashlib
import json
import os
from types import SimpleNamespace
from systems.b329_split_vllm_critic.run import HERE,ROOT,POLICY,FAMILIES,read,atomic
from systems.b138_state_aware_cascade.canonical import key


def prepare():
    from systems.b294_matched_fusion_control.grade import judge_module
    mod=judge_module()
    gold={r['question_id']:r for r in read(ROOT/'experiments/b322_scope_fullbenchmark/DIAGNOSTIC.jsonl')}
    requests={};mapping={};reused=0
    (HERE/'teacher/primary').mkdir(parents=True,exist_ok=True)
    for backend in ['native','split']:
        for family in FAMILIES:
            for path in (HERE/backend/family).glob('*.json'):
                r=json.loads(path.read_text())
                if not (r.get('complete') or r.get('execution_finished')):continue
                g=gold[r['id']]
                items=[(backend,mode,v['answer']) for mode,v in r['modes'].items()]
                items += [(backend+'_warm',mode,v['answer']) for mode,v in r.get('warmup',{}).items()
                    if 'answer' in v and v['answer']!=r['modes'][mode]['answer']]
                for label,mode,body in items:
                    uid=key(r['id'],body)
                    mapping[label+'::'+family+'::'+mode+'::'+r['id']]=uid
                    request=dict(uid=uid,id=r['id'],question=g['question'],reference=g['reference_answer'],draft=body)
                    requests[uid]=request
                    target=HERE/'teacher/primary'/(uid+'.json')
                    if target.exists():continue
                    if not body.strip():
                        atomic(target,dict(uid=uid,judge=dict(correct=False,factually_correct=False,complete=False),deterministic_empty=True));continue
                    prompt='Candidate type: final_answer\nQuestion: '+g['question']+'\nReference answer: '+g['reference_answer']+'\nCandidate:\n'+body
                    expected=hashlib.sha256((mod.SYSTEM+prompt).encode()).hexdigest()
                    for bank in [POLICY/'benchmark',ROOT/'experiments/b322_scope_fullbenchmark']:
                        previous=bank/'teacher/primary'/(uid+'.json')
                        if previous.exists() and json.loads(previous.read_text()).get('prompt_sha256')==expected:
                            os.link(previous,target);reused+=1;break
    measured=sum(k.startswith(('native::','split::')) for k in mapping)
    assert measured==48,('Requires all12 model/question pairs and both modes/backends.',measured)
    (HERE/'teacher/primary_inputs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in sorted(requests.values(),key=lambda r:r['uid'])))
    (HERE/'teacher/support_inputs.jsonl').write_text('')
    atomic(HERE/'teacher/PRIMARY_MAP.json',mapping)
    atomic(HERE/'teacher/PREPARATION.json',dict(anonymous=True,offline_only=True,groups=12,unique=len(requests),new_exact_prompt_reuse=reused,
        not_training_or_calibration=True,backend_port_diagnostic=True,no_policy_or_threshold_fitting=True))


def judge(a):
    import systems.b156_native_source_clean_policy.teacher as base
    base.HERE=HERE
    base.judge(SimpleNamespace(endpoint=a.endpoint,shard_index=0,num_shards=1,input_tag='',span_preflight=False))
    for r in read(HERE/'teacher/primary_inputs.jsonl'):
        v=json.loads((HERE/'teacher/primary'/(r['uid']+'.json')).read_text())
        assert all(isinstance(v['judge'].get(k),bool) for k in ['correct','factually_correct','complete']),r['uid']
        assert v.get('finish_reason','stop')=='stop',('Unfinished judge response',r['uid'])
    atomic(HERE/'teacher/COMPLETE.json',dict(unique=len(read(HERE/'teacher/primary_inputs.jsonl')),offline_only=True,all_three_flags_valid=True))
    from systems.b329_split_vllm_critic.report import main
    main()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge']);p.add_argument('--endpoint',default='http://127.0.0.1:8000/v1/chat/completions');a=p.parse_args()
    prepare() if a.phase=='prepare' else judge(a)
