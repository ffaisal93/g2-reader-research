"""Frozen primary-rubric control labels for actual FIT expert outputs."""
import argparse,hashlib,json,os,time
from types import SimpleNamespace
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
from systems.b294_matched_fusion_control.grade import judge_module
HERE=ROOT/'experiments/b296_actual_expert_training'

def prepare():
    rows={r['id']:r for r in read(HERE/'INPUTS.jsonl')};gold={r['question_id']:r for r in read(HERE/'DIAGNOSTIC.jsonl')};requests={};mapping={};mod=judge_module();groups=0;reused=0
    for family in ['q3','q35','gemma4_e4b']:
        for p in (HERE/'records'/family).glob('*.json'):
            v=json.loads(p.read_text())
            if not v.get('complete'):continue
            g=gold[v['id']];assert g['question']==rows[v['id']]['question'];groups+=1
            for arm,text in v['answers'].items():
                uid=key(v['id'],text);requests[uid]=dict(uid=uid,id=v['id'],question=g['question'],draft=text,reference=g['reference_answer']);mapping[family+'::'+arm+'::'+v['id']]=uid
    for uid,r in requests.items():
        dest=HERE/'teacher/primary'/(uid+'.json')
        if dest.exists():continue
        if not r['draft'].strip():atomic(dest,dict(uid=uid,judge=dict(correct=False,factually_correct=False,complete=False,rationale='Empty candidate.'),deterministic_empty=True));continue
        prompt='Candidate type: final_answer\nQuestion: '+r['question']+'\nReference answer: '+r['reference']+'\nCandidate:\n'+r['draft'];sha=hashlib.sha256((mod.SYSTEM+prompt).encode()).hexdigest()
        for name in ['b286_representative_training_actors','b194_joint_reuse_value']:
            old=ROOT/'experiments'/name/'teacher/primary'/(uid+'.json')
            if old.exists() and json.loads(old.read_text()).get('prompt_sha256')==sha:
                dest.parent.mkdir(parents=True,exist_ok=True);os.link(old,dest);reused+=1;break
    write(HERE/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/PRIMARY_MAP.json',mapping)
    atomic(HERE/'teacher/PRIMARY_PREPARATION.json',dict(groups=groups,expected_groups=705,unique=len(requests),new_exact_prompt_reuse=reused,primary_rubric_unchanged=True,training_only=True,source_audit_required_before_weight_updates=True,teacher_not_online=True));print(json.dumps(dict(groups=groups,unique=len(requests),new_reuse=reused)))

def judge(a):
    import systems.b156_native_source_clean_policy.teacher as base
    base.HERE=HERE
    # Stable question ownership is unaffected when completed expert groups grow.
    rows=[r for r in read(HERE/'teacher/primary_inputs.jsonl') if int(hashlib.sha256(r['id'].encode()).hexdigest(),16)%a.num_shards==a.shard_index]
    tag='_owned_'+str(a.shard_index)
    rows=[r for r in rows if not (HERE/'teacher/primary'/(r['uid']+'.json')).exists()]
    for offset in range(0,len(rows),64):
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-75:return
        write(HERE/'teacher'/('primary_inputs'+tag+'.jsonl'),rows[offset:offset+64]);write(HERE/'teacher'/('support_inputs'+tag+'.jsonl'),[])
        base.judge(SimpleNamespace(endpoint=a.endpoint,shard_index=0,num_shards=1,input_tag=tag,span_preflight=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge']);p.add_argument('--endpoint',default='http://127.0.0.1:8000/v1/chat/completions');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=2);a=p.parse_args();prepare() if a.phase=='prepare' else judge(a)
