"""Unchanged offline rubric on CAL proposals only, never a new test score."""
import argparse,hashlib,json,os,time
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b320_cheap_fusion_option.collect import HERE
from systems.b138_state_aware_cascade.canonical import key
def prepare():
    gold={r['question_id']:r for r in read(HERE/'DIAGNOSTIC.jsonl')};requests={};mapping={};groups=0
    from systems.b294_matched_fusion_control.grade import judge_module
    system=judge_module().SYSTEM
    for f in ['q3','q35','gemma4_e4b']:
        inputs={r['id']:r for r in read(HERE/'inputs'/(f+'.jsonl'))}
        for p in (HERE/'records'/f).glob('*.json'):
            r=json.loads(p.read_text())
            if not r.get('complete'):continue
            source=inputs[r['id']];assert r['input_sha256']==hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest();g=gold[r['id']];assert g['question']==source['question'];text=r['answer'];uid=key(r['id'],text);requests[uid]=dict(uid=uid,id=r['id'],question=g['question'],draft=text,reference=g['reference_answer']);mapping[f+'::'+r['id']]=uid;groups+=1
    reused=0
    for uid,r in requests.items():
        dest=HERE/'teacher/primary'/(uid+'.json')
        if dest.exists():continue
        if not r['draft'].strip():atomic(dest,dict(uid=uid,judge=dict(correct=False,factually_correct=False,complete=False,rationale='Empty candidate.'),deterministic_empty=True));continue
        prompt='Candidate type: final_answer\nQuestion: '+r['question']+'\nReference answer: '+r['reference']+'\nCandidate:\n'+r['draft'];sha=hashlib.sha256((system+prompt).encode()).hexdigest()
        for name in ['b286_representative_training_actors','b298_expanded_source_calibration','b294_matched_fusion_control']:
            old=ROOT/'experiments'/name/'teacher/primary'/(uid+'.json')
            if old.exists() and json.loads(old.read_text()).get('prompt_sha256')==sha:dest.parent.mkdir(parents=True,exist_ok=True);os.link(old,dest);reused+=1;break
    write(HERE/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/PRIMARY_MAP.json',mapping);atomic(HERE/'teacher/PRIMARY_PREPARATION.json',dict(groups=groups,expected_groups=402,unique=len(requests),new_exact_reuse=reused,training_dev_calibration_only=True,not_a_test_result=True));print(json.dumps(dict(groups=groups,unique=len(requests),reused=reused)),flush=True)
def live(a):
    import systems.b296_actual_expert_training.primary as base
    base.HERE=HERE
    while time.time()<float(os.environ.get('SLURM_JOB_END_TIME','inf'))-80:
        base.judge(a);prep=json.loads((HERE/'teacher/PRIMARY_PREPARATION.json').read_text());owned=[r for r in read(HERE/'teacher/primary_inputs.jsonl') if int(hashlib.sha256(r['id'].encode()).hexdigest(),16)%a.num_shards==a.shard_index]
        if prep['groups']==402 and all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in owned):return
        time.sleep(10)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','live']);p.add_argument('--endpoint',default='http://127.0.0.1:8000/v1/chat/completions');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=2);a=p.parse_args();prepare() if a.phase=='prepare' else live(a)
