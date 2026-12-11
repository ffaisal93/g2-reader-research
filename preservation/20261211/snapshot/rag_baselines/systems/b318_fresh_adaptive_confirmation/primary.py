"""Offline frozen-rubric confirmation labels; never train on these labels."""
import argparse,hashlib,json,time,os
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b318_fresh_adaptive_confirmation.reserve import HERE
from systems.b138_state_aware_cascade.canonical import key
def prepare():
    inputs={r['id']:r for r in read(HERE/'INPUTS.jsonl')};gold={r['question_id']:r for r in read(HERE/'diagnostic.jsonl')};requests={};mapping={};groups=0
    for family in ['q3','q35','gemma4_e4b']:
        for p in (HERE/'records'/family).glob('*.json'):
            r=json.loads(p.read_text())
            if not r.get('complete'):continue
            assert r['input_sha256']==hashlib.sha256(json.dumps(inputs[r['id']],sort_keys=True).encode()).hexdigest();g=gold[r['id']];assert g['question']==inputs[r['id']]['question'];groups+=1
            for arm,text in r['answers'].items():
                uid=key(r['id'],text);requests[uid]=dict(uid=uid,id=r['id'],question=g['question'],draft=text,reference=g['reference_answer']);mapping[family+'::'+arm+'::'+r['id']]=uid
    write(HERE/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/PRIMARY_MAP.json',mapping);atomic(HERE/'teacher/PRIMARY_PREPARATION.json',dict(groups=groups,expected_groups=144,unique=len(requests),anonymous=True,known_reference_only_in_offline_grader=True,confirmation_labels_never_used_in_training_or_thresholds=True,unchanged_primary_rubric=True))
    print(json.dumps(dict(groups=groups,unique=len(requests))))
def judge(a):
    import systems.b296_actual_expert_training.primary as base
    base.HERE=HERE;base.judge(a)
def live(a):
    # Grade completed groups while later, already-frozen QA requests run.
    # Only file completion is observed by the scheduler, never label values.
    while time.time()<float(os.environ.get('SLURM_JOB_END_TIME','inf'))-80:
        judge(a);prep=json.loads((HERE/'teacher/PRIMARY_PREPARATION.json').read_text());owned=[r for r in read(HERE/'teacher/primary_inputs.jsonl') if int(hashlib.sha256(r['id'].encode()).hexdigest(),16)%a.num_shards==a.shard_index]
        if prep['groups']==144 and all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in owned):return
        time.sleep(10)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','live']);p.add_argument('--endpoint',default='http://127.0.0.1:8000/v1/chat/completions');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=2);a=p.parse_args();prepare() if a.phase=='prepare' else live(a) if a.phase=='live' else judge(a)
