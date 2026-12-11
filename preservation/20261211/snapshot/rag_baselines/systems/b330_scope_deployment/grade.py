"""Anonymous backend-comparison labels; never consumed by the deployed policy."""
import argparse
import hashlib
import json
import os
from types import SimpleNamespace
from systems.b330_scope_deployment.audit import HERE,ROOT,POLICY,FAMILIES,read,atomic
from systems.b330_scope_deployment.collect import closed,stem
from systems.b138_state_aware_cascade.canonical import key


def prepare(full=False):
    from systems.b294_matched_fusion_control.grade import judge_module
    mod=judge_module()
    gold={r['question_id']:r for r in read(ROOT/'experiments/b322_scope_fullbenchmark/DIAGNOSTIC.jsonl')}
    requests={};mapping={};reused=0
    phase='full' if full else 'balanced'
    dest=HERE/phase/'teacher';(dest/'primary').mkdir(parents=True,exist_ok=True)
    for family in FAMILIES:
        for row in read(HERE/('FULL_INPUTS.jsonl' if full else 'BALANCED_INPUTS.jsonl')):
            if not full:assert closed(family,row),(family,row['id'])
            g=gold[row['id']]
            for backend in (['split'] if full else ['native','split']):
                r=json.loads(((HERE/'full/records'/family if full else HERE/'balanced'/backend/family)/stem(row)).read_text())
                assert r['complete']
                items=[(backend,k,v['answer']) for k,v in r['modes'].items()]
                items += [(backend+'_warm',k,v['answer']) for k,v in r.get('warmup',{}).items() if v['answer']!=r['modes'][k]['answer']]
                for label,mode,body in items:
                    uid=key(r['id'],body)
                    mapping[label+'::'+family+'::'+mode+'::'+r['id']]=uid
                    requests[uid]=dict(uid=uid,id=r['id'],question=g['question'],reference=g['reference_answer'],draft=body)
                    target=dest/'primary'/(uid+'.json')
                    if target.exists():continue
                    if not body.strip():
                        atomic(target,dict(uid=uid,judge=dict(correct=False,factually_correct=False,complete=False),deterministic_empty=True));continue
                    prompt='Candidate type: final_answer\nQuestion: '+g['question']+'\nReference answer: '+g['reference_answer']+'\nCandidate:\n'+body
                    expected=hashlib.sha256((mod.SYSTEM+prompt).encode()).hexdigest()
                    for bank in [HERE/'balanced',ROOT/'experiments/b329_split_vllm_critic',POLICY/'benchmark',ROOT/'experiments/b322_scope_fullbenchmark']:
                        previous=bank/'teacher/primary'/(uid+'.json')
                        if previous.exists() and json.loads(previous.read_text()).get('prompt_sha256')==expected:
                            os.link(previous,target);reused+=1;break
    assert sum(k.startswith(('native::','split::')) for k in mapping)==(13626 if full else 1200)
    (dest/'primary_inputs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in sorted(requests.values(),key=lambda r:r['uid'])))
    (dest/'support_inputs.jsonl').write_text('')
    atomic(dest/'PRIMARY_MAP.json',mapping)
    atomic(dest/'PREPARATION.json',dict(unique=len(requests),exact_prompt_reuse=reused,anonymous=True,offline_only=True,no_policy_fitting=True))


def prepare_concurrency():
    from systems.b294_matched_fusion_control.grade import judge_module
    mod=judge_module();gold={r['question_id']:r for r in read(ROOT/'experiments/b322_scope_fullbenchmark/DIAGNOSTIC.jsonl')}
    dest=HERE/'concurrency/teacher';(dest/'primary').mkdir(parents=True,exist_ok=True)
    requests={};mapping={};reused=0
    for family in FAMILIES:
        for replicate in range(4):
            for concurrency in [1,4,8]:
                for mode in ['compiled','fusion']:
                    record=json.loads((HERE/'concurrency'/family/('replicate'+str(replicate))/(str(concurrency)+'_'+mode+'.json')).read_text())
                    assert len(record['values'])==10
                    for row in record['values']:
                        g=gold[row['id']];body=row['result']['answer'];uid=key(row['id'],body)
                        mapping['split::'+family+'::'+mode+'_c'+str(concurrency)+'_r'+str(replicate)+'::'+row['id']]=uid
                        requests[uid]=dict(uid=uid,id=row['id'],question=g['question'],reference=g['reference_answer'],draft=body)
                        target=dest/'primary'/(uid+'.json')
                        if target.exists():continue
                        if not body.strip():
                            atomic(target,dict(uid=uid,judge=dict(correct=False,factually_correct=False,complete=False),deterministic_empty=True));continue
                        prompt='Candidate type: final_answer\nQuestion: '+g['question']+'\nReference answer: '+g['reference_answer']+'\nCandidate:\n'+body
                        expected=hashlib.sha256((mod.SYSTEM+prompt).encode()).hexdigest()
                        for bank in [HERE/'balanced',HERE/'full',ROOT/'experiments/b329_split_vllm_critic',POLICY/'benchmark',ROOT/'experiments/b322_scope_fullbenchmark']:
                            previous=bank/'teacher/primary'/(uid+'.json')
                            if previous.exists() and json.loads(previous.read_text()).get('prompt_sha256')==expected:
                                os.link(previous,target);reused+=1;break
    assert len(mapping)==720
    (dest/'primary_inputs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in sorted(requests.values(),key=lambda r:r['uid'])))
    (dest/'support_inputs.jsonl').write_text('');atomic(dest/'PRIMARY_MAP.json',mapping)
    atomic(dest/'PREPARATION.json',dict(unique=len(requests),exact_prompt_reuse=reused,anonymous=True,offline_only=True,no_policy_fitting=True))


def judge(a):
    import systems.b156_native_source_clean_policy.teacher as base
    phase='concurrency' if a.concurrency else 'full' if a.full else 'balanced'
    base.HERE=HERE/phase
    base.judge(SimpleNamespace(endpoint=a.endpoint,shard_index=a.shard_index,num_shards=a.num_shards,input_tag='',span_preflight=False))
    rows=read(HERE/phase/'teacher/primary_inputs.jsonl')
    for r in rows[a.shard_index::a.num_shards]:
        value=json.loads((HERE/phase/'teacher/primary'/(r['uid']+'.json')).read_text())
        assert all(isinstance(value['judge'].get(k),bool) for k in ['correct','factually_correct','complete'])
        assert value.get('finish_reason','stop')=='stop',r['uid']
    atomic(HERE/phase/'teacher'/('COMPLETE_'+str(a.shard_index)+'.json'),dict(shard=a.shard_index,num_shards=a.num_shards,all_flags_valid=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge']);p.add_argument('--endpoint',default='http://127.0.0.1:8000/v1/chat/completions');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=4);p.add_argument('--full',action='store_true');p.add_argument('--concurrency',action='store_true');a=p.parse_args()
    (prepare_concurrency() if a.concurrency else prepare(a.full)) if a.phase=='prepare' else judge(a)
