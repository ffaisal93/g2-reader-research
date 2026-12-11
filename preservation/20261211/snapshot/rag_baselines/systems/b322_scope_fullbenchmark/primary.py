"""Stream anonymous frozen-rubric offline grading; no policy feedback."""
import argparse,hashlib,json,os,time
from systems.b322_scope_fullbenchmark.data import HERE,FAMILIES,ARMS,ROOT,read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
from systems.b294_matched_fusion_control.grade import judge_module
def prepare():
    gold={r['question_id']:r for r in read(HERE/'DIAGNOSTIC.jsonl')};requests={};mapping={};groups=0;mod=judge_module()
    for f in FAMILIES:
        for p in (HERE/'records'/f).glob('*.json'):
            r=json.loads(p.read_text())
            if not r.get('complete'):continue
            assert set(r['answers'])==set(ARMS);g=gold[r['id']];groups+=1
            for arm,text in r['answers'].items():
                uid=key(r['id'],text);requests[uid]=dict(uid=uid,id=r['id'],question=g['question'],draft=text,reference=g['reference_answer']);mapping[f+'::'+arm+'::'+r['id']]=uid
    # The grader consumes only completed, immutable student records. Empty means failure.
    for uid,r in requests.items():
        p=HERE/'teacher/primary'/(uid+'.json')
        if not p.exists() and not r['draft'].strip():atomic(p,dict(uid=uid,judge=dict(correct=False,factually_correct=False,complete=False,rationale='Empty candidate.'),deterministic_empty=True))
    write(HERE/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/PRIMARY_MAP.json',mapping)
    atomic(HERE/'teacher/PRIMARY_PREPARATION.json',dict(groups=groups,expected_groups=6813,unique=len(requests),anonymous=True,no_online_teacher=True,no_fit_or_policy_selection=True,system_sha256=hashlib.sha256(mod.SYSTEM.encode()).hexdigest()))
    print(json.dumps(dict(groups=groups,unique=len(requests))),flush=True)
def judge(a):
    import systems.b296_actual_expert_training.primary as base
    base.HERE=HERE;base.judge(a)
def live(a):
    while time.time()<float(os.environ.get('SLURM_JOB_END_TIME','inf'))-90:
        prep=HERE/'teacher/PRIMARY_PREPARATION.json'
        if not prep.exists():time.sleep(10);continue
        judge(a)
        rows=[r for r in read(HERE/'teacher/primary_inputs.jsonl') if int(hashlib.sha256(r['id'].encode()).hexdigest(),16)%a.num_shards==a.shard_index]
        if json.loads(prep.read_text())['groups']==6813 and all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in rows):return
        time.sleep(10)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','live']);p.add_argument('--endpoint',default='http://127.0.0.1:8000/v1/chat/completions');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=16);a=p.parse_args();prepare() if a.phase=='prepare' else live(a)
