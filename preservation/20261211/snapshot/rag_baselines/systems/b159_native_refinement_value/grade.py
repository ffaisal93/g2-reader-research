"""Grade FIT continuations offline; calibration labels never update weights."""
import argparse,json,os
from types import SimpleNamespace
from systems.b159_native_refinement_value.collect import HERE,SOURCE
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key

def prepare():
    gold={r['question_id']:r for r in read(SOURCE/'splits/fit/diagnostic.jsonl')};assert len(gold)==512
    inputs={};mapping={}
    for family in ['q3','q35','gemma4_e4b']:
        records=list((HERE/'reference'/family).glob('*.json'));assert len(records)==512
        for path in records:
            r=json.loads(path.read_text());g=gold[r['id']];uid=key(r['id'],r['answer'])
            inputs[uid]=dict(uid=uid,id=r['id'],question=g['question'],draft=r['answer'],reference=g['reference_answer'])
            mapping[family+'::'+r['id']]=uid
    for uid in inputs:
        old=SOURCE/'teacher/primary'/(uid+'.json');dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        if old.exists() and not dest.exists():os.link(old,dest)
    write(HERE/'teacher/primary_inputs.jsonl',sorted(inputs.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[])
    atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(questions=512,unique_candidates=len(inputs),fit_only=True,no_calibration_or_confirmation_in_weight_labels=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=2);a=p.parse_args()
    if a.phase=='prepare':prepare()
    else:
        import systems.b156_native_source_clean_policy.teacher as original
        original.HERE=HERE;original.judge(SimpleNamespace(endpoint='http://127.0.0.1:8000/v1/chat/completions',shard_index=a.shard_index,num_shards=a.num_shards,input_tag='',span_preflight=False))
