"""Anonymous primary rubric, with exact prompt-bound label reuse only."""
import argparse,hashlib,importlib.util,json,os
from types import SimpleNamespace
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
HERE=ROOT/'experiments/b294_matched_fusion_control'
ACTORS=ROOT/'experiments/b286_representative_training_actors'

def judge_module():
    spec=importlib.util.spec_from_file_location('matched_fusion_primary',ROOT/'experiments/b83_qwen35_2b_live_router/scripts/judge.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def prepare():
    rows=read(HERE/'INPUTS.jsonl');gold={r['question_id']:r for r in read(ACTORS/'DIAGNOSTIC.jsonl')};mapping={};requests={};mod=judge_module();reused=0
    for family in ['q3','q35','gemma4_e4b']:
        for row in rows:
            path=HERE/'records'/family/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json');v=json.loads(path.read_text());assert v['complete']
            g=gold[row['id']];assert g['question']==row['question'];text=v['answer'];uid=key(row['id'],text)
            requests[uid]=dict(uid=uid,id=row['id'],question=row['question'],draft=text,reference=g['reference_answer']);mapping[family+'::'+row['id']]=uid
    for uid,r in requests.items():
        old=ACTORS/'teacher/primary'/(uid+'.json');dest=HERE/'teacher/primary'/(uid+'.json')
        if dest.exists() or not old.exists():continue
        v=json.loads(old.read_text());prompt='Candidate type: final_answer\nQuestion: '+r['question']+'\nReference answer: '+r['reference']+'\nCandidate:\n'+r['draft']
        if not r['draft'].strip():assert v.get('deterministic_empty')
        else:assert v['prompt_sha256']==hashlib.sha256((mod.SYSTEM+prompt).encode()).hexdigest()
        dest.parent.mkdir(parents=True,exist_ok=True);os.link(old,dest);reused+=1
    write(HERE/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/MAP.json',mapping)
    atomic(HERE/'teacher/PREPARATION.json',dict(questions=128,models=3,unique=len(requests),exact_prompt_bound_reuse=reused,anonymous=True,no_source_audit_claim=True,no_teacher_online=True,no_student_updates=True))

def judge(a):
    import systems.b156_native_source_clean_policy.teacher as base
    base.HERE=HERE;base.judge(SimpleNamespace(endpoint='http://127.0.0.1:8000/v1/chat/completions',shard_index=a.shard_index,num_shards=a.num_shards,input_tag='',span_preflight=False))

def report():
    import numpy as np
    mapping=json.loads((HERE/'teacher/MAP.json').read_text());split=json.loads((ROOT/'experiments/b292_trained_source_critic/CALIBRATION_SPLIT.json').read_text());result={}
    policy=json.loads((ROOT/'experiments/b293_late_source_comparison/RESULTS.json').read_text())['models']
    for family in ['q3','q35','gemma4_e4b']:
        subsets={}
        for name,ids in [('selection',split['selection_ids']),('check',split['check_ids'])]:
            flags=[]
            for qid in ids:
                v=json.loads((HERE/'teacher/primary'/(mapping[family+'::'+qid]+'.json')).read_text())['judge'];flags.append([int(v[k]) for k in ['correct','factually_correct','complete']])
            counts=np.asarray(flags).sum(0).tolist();subsets[name]=dict(n=len(ids),counts=counts)
            held=policy.get(family,{}).get('held_source_check')
            if name=='check' and held:subsets[name]['frozen_policy_meets_fusion_each_metric']=bool(np.all(np.array(held['counts'])>=counts))
        result[family]=subsets
    atomic(HERE/'RESULTS.json',dict(models=result,aligned_input_fusion_control=True,all_three_generation_caps512=True,not_actual_serving=True,existing_development_not_independent_confirmation=True,no_main_table_change=True));print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);a=p.parse_args();judge(a) if a.phase=='judge' else globals()[a.phase]()
