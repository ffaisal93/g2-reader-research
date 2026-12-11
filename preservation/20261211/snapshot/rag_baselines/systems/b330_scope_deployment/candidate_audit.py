"""Offline diagnostic of cached candidate coverage. No policy fitting or oracle deployment."""
import argparse
import hashlib
import json
import os
import fcntl
from types import SimpleNamespace
from systems.b330_scope_deployment.audit import HERE,ROOT,POLICY,read,atomic
from systems.b330_scope_deployment.collect import stem
from systems.b138_state_aware_cascade.canonical import key

AUDIT=HERE/'candidate_audit'
KEYS=['correct','factually_correct','complete']


def prepare():
    from systems.b294_matched_fusion_control.grade import judge_module
    from systems.b139_shared_prefix_controller.run import answer
    from systems.b104_visdom_reader.run_visdom import extract_sections
    mod=judge_module();gold={r['question_id']:r for r in read(ROOT/'experiments/b322_scope_fullbenchmark/DIAGNOSTIC.jsonl')}
    requests={};cases=[];reused=0;dest=AUDIT/'teacher';(dest/'primary').mkdir(parents=True,exist_ok=True)
    for row in read(HERE/'BALANCED_INPUTS.jsonl'):
        g=gold[row['id']];case=dict(id=row['id'],dataset=row['dataset'],backends={})
        for backend in ['native','split']:
            record=json.loads((HERE/'balanced'/backend/'q35'/stem(row)).read_text())['modes']['compiled']
            stages={r['stage']:r for r in record['trace']};candidates={'selected':record['answer']}
            for stage in ['joint','text','solve','visual_expert']:
                if stage not in stages:continue
                body=stages[stage]['answer']
                if stage=='solve':body=answer(body) or stages.get('joint',{}).get('answer','')
                if stage=='visual_expert':body=extract_sections(body)['Answer'].strip()
                candidates[stage]=body
            uids={}
            for stage,body in candidates.items():
                uid=key(row['id'],body);uids[stage]=uid
                requests[uid]=dict(uid=uid,id=row['id'],question=g['question'],reference=g['reference_answer'],draft=body)
                target=dest/'primary'/(uid+'.json')
                if target.exists():continue
                if not body.strip():
                    atomic(target,dict(uid=uid,judge={k:False for k in KEYS},deterministic_empty=True));continue
                prompt='Candidate type: final_answer\nQuestion: '+g['question']+'\nReference answer: '+g['reference_answer']+'\nCandidate:\n'+body
                expected=hashlib.sha256((mod.SYSTEM+prompt).encode()).hexdigest()
                for bank in [HERE/'balanced',POLICY/'benchmark',ROOT/'experiments/b322_scope_fullbenchmark']:
                    p=bank/'teacher/primary'/(uid+'.json')
                    if p.exists():
                        value=json.loads(p.read_text())
                        if value.get('prompt_sha256')==expected and value.get('finish_reason','stop')=='stop' and all(isinstance(value['judge'].get(k),bool) for k in KEYS):
                            os.link(p,target);reused+=1;break
            case['backends'][backend]=dict(candidate_uids=uids,action=record['action'])
        cases.append(case)
    (dest/'primary_inputs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in sorted(requests.values(),key=lambda r:r['uid'])))
    (dest/'support_inputs.jsonl').write_text('');atomic(AUDIT/'CASES.json',cases)
    atomic(dest/'PREPARATION.json',dict(unique=len(requests),exact_prompt_reuse=reused,questions=100,
        all_cases_included_not_just_losses=True,cached_candidates_only=True,no_new_qa_generation=True,
        reference_only_in_offline_judge=True,no_policy_fitting=True,oracle_results_are_diagnostic_upper_bounds_not_a_deployable_system=True))


def judge(a):
    import systems.b156_native_source_clean_policy.teacher as base
    base.HERE=AUDIT
    base.judge(SimpleNamespace(endpoint=a.endpoint,shard_index=a.shard_index,num_shards=a.num_shards,input_tag='',span_preflight=False))
    for row in read(AUDIT/'teacher/primary_inputs.jsonl')[a.shard_index::a.num_shards]:
        v=json.loads((AUDIT/'teacher/primary'/(row['uid']+'.json')).read_text())
        assert all(isinstance(v['judge'].get(k),bool) for k in KEYS) and v.get('finish_reason','stop')=='stop',row['uid']
    atomic(AUDIT/'teacher'/('COMPLETE_'+str(a.shard_index)+'.json'),dict(shard=a.shard_index,valid=True))
    if all((AUDIT/'teacher'/('COMPLETE_'+str(i)+'.json')).exists() for i in range(4)):report()


def report():
    with (AUDIT/'REPORT.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert all((AUDIT/'teacher'/('COMPLETE_'+str(i)+'.json')).exists() for i in range(4))
        cases=json.loads((AUDIT/'CASES.json').read_text());summary={};losses=[]
        def grade(uid):return json.loads((AUDIT/'teacher/primary'/(uid+'.json')).read_text())['judge']
        def avg(g):return sum(g[k] for k in KEYS)/3
        for backend in ['native','split']:
            selected=[];best=[];complete=[]
            for row in cases:
                candidates=row['backends'][backend]['candidate_uids'];grades=[grade(u) for u in set(candidates.values())]
                selected.append(avg(grade(candidates['selected'])));best.append(max(map(avg,grades)));complete.append(any(g['complete'] for g in grades))
            summary[backend]=dict(selected_avg3=100*sum(selected)/100,candidate_oracle_avg3=100*sum(best)/100,
                candidate_oracle_complete=100*sum(complete)/100,not_an_evaluated_deployable_policy=True)
        for row in cases:
            n=row['backends']['native']['candidate_uids'];s=row['backends']['split']['candidate_uids']
            if grade(n['selected'])['complete'] and not grade(s['selected'])['complete']:
                available=[stage for stage,uid in s.items() if grade(uid)['complete']]
                losses.append(dict(id=row['id'],dataset=row['dataset'],split_has_complete_alternative=bool(available),complete_alternative_stages=available))
        atomic(AUDIT/'RESULTS.json',dict(q35=summary,completeness_losses=losses,
            policy_fitting_on_these_outcomes=False,oracle_upper_bound_not_a_system_score=True,
            warning='Same automatic rubric; cached and fresh judgments can disagree on semantically similar answers. Do not selectively discard unfavorable labels.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report']);p.add_argument('--endpoint',default='http://127.0.0.1:8000/v1/chat/completions');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=4);a=p.parse_args()
    prepare() if a.phase=='prepare' else report() if a.phase=='report' else judge(a)
