"""Unchanged offline primary labels; exact prompt-identity checked cache reuse."""
import argparse,hashlib,importlib.util,json,os,time
from types import SimpleNamespace
from systems.b286_representative_training_actors.run import HERE,FAMILIES
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b138_state_aware_cascade.canonical import key

def prepare():
    gold={r['question_id']:r for r in read(HERE/'DIAGNOSTIC.jsonl')};inputs={r['id']:r for r in read(HERE/'INPUTS.jsonl')};requests={};supports={};mapping={};support_mapping={}
    for family in FAMILIES:
        values=[json.loads(p.read_text()) for p in (HERE/'records'/family).glob('*.json')];assert len(values)==640 and all(v['complete'] for v in values)
        for value in values:
            r=gold[value['id']]
            for arm,v in value['arms'].items():
                uid=key(value['id'],v['answer']);mapping[family+'::'+arm+'::'+value['id']]=uid;requests[uid]=dict(uid=uid,id=value['id'],question=r['question'],draft=v['answer'],reference=r['reference_answer'])
                if arm=='text':
                    chunks=inputs[value['id']]['policy_chunks'];sid=hashlib.sha256(json.dumps([value['id'],v['answer'],chunks],sort_keys=True).encode()).hexdigest();supports[sid]=dict(uid=sid,primary_uid=uid,id=value['id'],question=r['question'],draft=v['answer'],policy_chunks=chunks);support_mapping[family+'::'+value['id']]=sid
    spec=importlib.util.spec_from_file_location('identity_grade286',ROOT/'experiments/b83_qwen35_2b_live_router/scripts/judge.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    banks=[ROOT/'experiments'/e/'teacher/primary' for e in ['b194_joint_reuse_value','b283_human_chart_expert_rollouts','b274_source_view_operator_probe']];reused=0;mismatch=0
    for uid,r in requests.items():
        dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():continue
        prompt='Candidate type: final_answer\nQuestion: '+r['question']+'\nReference answer: '+r['reference']+'\nCandidate:\n'+r['draft'];expected=hashlib.sha256((mod.SYSTEM+prompt).encode()).hexdigest()
        for bank in banks:
            old=bank/(uid+'.json')
            if not old.exists():continue
            value=json.loads(old.read_text())
            if value.get('prompt_sha256')==expected or not r['draft'].strip() and value.get('deterministic_empty'):
                try:os.link(old,dest);reused+=1
                except FileExistsError:pass
                break
            mismatch+=1
    write(HERE/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',sorted(supports.values(),key=lambda r:r['uid']));atomic(HERE/'teacher/SUPPORT_MAP.json',support_mapping);atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(unique=len(requests),source_support_candidates=len(supports),exact_prompt_cache_reused=reused,mismatched_cache_not_reused=mismatch,unchanged_primary_rubric=True,source_audit='T-only actual passages: exact source span selection plus independent excerpt verification; only primary all3 candidates incur source calls.',training_only=True))

def judge(args):
    import systems.b156_native_source_clean_policy.teacher as primary
    primary.HERE=HERE
    # Stable source-question ownership permits annotation while independent
    # reader jobs checkpoint new arms. No UID can migrate to another writer.
    inputs={r['id']:r for r in read(HERE/'INPUTS.jsonl') if int(hashlib.sha256(r['id'].encode()).hexdigest(),16)%args.num_shards==args.shard_index};gold={r['question_id']:r for r in read(HERE/'DIAGNOSTIC.jsonl')};tag='_stream_'+str(args.shard_index)
    spec=importlib.util.spec_from_file_location('stream_identity286',ROOT/'experiments/b83_qwen35_2b_live_router/scripts/judge.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    banks=[ROOT/'experiments'/e/'teacher/primary' for e in ['b194_joint_reuse_value','b283_human_chart_expert_rollouts','b274_source_view_operator_probe']]
    while time.time()<float(os.environ.get('SLURM_JOB_END_TIME','inf'))-80:
        requests={};supports={};complete=True
        controls=HERE.parent/'b288_full_reference_controls'
        if (controls/'PROTOCOL.json').exists():
            status=json.loads((controls/'STATUS.json').read_text()) if (controls/'STATUS.json').exists() else {};complete=bool(status.get('all_controls_ready'))
            if (controls/'PRIMARY_EXTRA.jsonl').exists():
                for r in read(controls/'PRIMARY_EXTRA.jsonl'):
                    if r['id'] not in inputs:continue
                    requests[r['uid']]=r;dest=HERE/'teacher/primary'/(r['uid']+'.json');dest.parent.mkdir(parents=True,exist_ok=True);old=banks[0]/(r['uid']+'.json')
                    if not dest.exists() and old.exists():
                        prompt='Candidate type: final_answer\nQuestion: '+r['question']+'\nReference answer: '+r['reference']+'\nCandidate:\n'+r['draft'];cached=json.loads(old.read_text())
                        if cached.get('prompt_sha256')==hashlib.sha256((mod.SYSTEM+prompt).encode()).hexdigest():
                            try:os.link(old,dest)
                            except FileExistsError:pass
        for qid,row in inputs.items():
            name=hashlib.sha256(qid.encode()).hexdigest()+'.json';g=gold[qid]
            for family in FAMILIES:
                path=HERE/'records'/family/name
                if not path.exists():complete=False;continue
                value=json.loads(path.read_text());complete=complete and value.get('complete',False)
                for arm,v in value['arms'].items():
                    uid=key(qid,v['answer']);r=dict(uid=uid,id=qid,question=g['question'],reference=g['reference_answer'],draft=v['answer']);requests[uid]=r;dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
                    if not dest.exists():
                        prompt='Candidate type: final_answer\nQuestion: '+r['question']+'\nReference answer: '+r['reference']+'\nCandidate:\n'+r['draft'];expected=hashlib.sha256((mod.SYSTEM+prompt).encode()).hexdigest()
                        for bank in banks:
                            old=bank/(uid+'.json')
                            if old.exists():
                                cached=json.loads(old.read_text())
                                if cached.get('prompt_sha256')==expected or not r['draft'].strip() and cached.get('deterministic_empty'):
                                    try:os.link(old,dest)
                                    except FileExistsError:pass
                                    break
                    if arm=='text':
                        sid=hashlib.sha256(json.dumps([qid,v['answer'],row['policy_chunks']],sort_keys=True).encode()).hexdigest();supports[sid]=dict(uid=sid,primary_uid=uid,id=qid,question=g['question'],draft=v['answer'],policy_chunks=row['policy_chunks'])
        write(HERE/'teacher'/('primary_inputs'+tag+'.jsonl'),list(requests.values()));write(HERE/'teacher'/('support_inputs'+tag+'.jsonl'),list(supports.values()))
        primary.judge(SimpleNamespace(endpoint='http://127.0.0.1:8000/v1/chat/completions',shard_index=0,num_shards=1,input_tag=tag,span_preflight=False,source_deadline=float(os.environ.get('SLURM_JOB_END_TIME','inf'))-85))
        if complete:return
        time.sleep(3)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=4);a=p.parse_args();prepare() if a.phase=='prepare' else judge(a)
