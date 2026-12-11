"""Offline anonymous grading of development continuations only."""
import argparse,hashlib,json,os
from types import SimpleNamespace
from systems.b158_native_continuation_value.collect import HERE,SOURCE
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key

def prepare():
    gold={r['question_id']:r for r in read(SOURCE/'splits/calibration/diagnostic.jsonl')};assert len(gold)==128
    inputs={};mapping={}
    for family in ['q3','q35','gemma4_e4b']:
        records=list((HERE/'reference'/family).glob('*.json'));assert len(records)==128
        for path in records:
            r=json.loads(path.read_text());g=gold[r['id']];answer=r['reference']['answer'];uid=key(r['id'],answer)
            assert all(r['cached_root_bitwise_parity'].values())
            inputs[uid]=dict(uid=uid,id=r['id'],question=g['question'],draft=answer,reference=g['reference_answer'])
            mapping[family+'::'+r['id']]=uid
    for uid in inputs:
        previous=SOURCE/'teacher/primary'/(uid+'.json');dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        if previous.exists() and not dest.exists():os.link(previous,dest)
    write(HERE/'teacher/primary_inputs.jsonl',sorted(inputs.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[])
    atomic(HERE/'teacher/MAP.json',mapping)
    atomic(HERE/'teacher/PREPARATION.json',dict(unique_candidates=len(inputs),questions=128,anonymous_family_identity_in_prompt=False,
        calibration_only=True,confirmation_used=False,exact_question_answer_grade_reuse_only=True,source_support_not_confused_with_relative_quality=True))

def judge(args):
    import systems.b156_native_source_clean_policy.teacher as original
    original.HERE=HERE
    original.judge(SimpleNamespace(endpoint=args.endpoint,shard_index=args.shard_index,num_shards=args.num_shards,input_tag='',span_preflight=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge']);p.add_argument('--endpoint',default='http://127.0.0.1:8000/v1/chat/completions');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=2);a=p.parse_args()
    prepare() if a.phase=='prepare' else judge(a)
