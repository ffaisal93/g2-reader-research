"""Real joint/full outcomes; trusted references appear only in this offline grader."""
import argparse,json,os
from systems.b194_joint_reuse_value.collect import HERE,ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key

def prepare():
    requests={};mapping={}
    for split,n in [('fit',512),('calibration',128)]:
        gold={r['question_id']:r for r in read(SOURCE/'splits'/split/'diagnostic.jsonl')}
        for family in ['q3','q35']:
            paths=list((HERE/'states'/split/family).glob('*.json'));assert len(paths)==n
            for p in paths:
                r=json.loads(p.read_text());g=gold[r['id']]
                for arm,field in [('joint','joint_answer'),('full','reference_answer')]:
                    text=r[field];uid=key(r['id'],text);requests[uid]=dict(uid=uid,id=r['id'],question=g['question'],draft=text,reference=g['reference_answer']);mapping[split+'::'+family+'::'+arm+'::'+r['id']]=uid
    banks=[SOURCE/'teacher/primary']+[ROOT/'experiments'/e/'teacher/primary' for e in ['b159_native_refinement_value','b158_native_continuation_value','b183_joint_cheap_control','b187_single_call_calibration','b188_q3_single_call_calibration','b191_joint_first_value','b192_reuse_joint_draft']]
    reused=0
    for uid in requests:
        dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        for bank in banks:
            old=bank/(uid+'.json')
            if old.exists():
                if not dest.exists():os.link(old,dest)
                reused+=1;break
    write(HERE/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/MAP.json',mapping)
    atomic(HERE/'teacher/PREPARATION.json',dict(unique_candidates=len(requests),exact_answer_prior_grades_reused=reused,fit_questions=512,calibration_questions=128,teacher_sees_no_model_or_method_identity=True,confirmation_questions_included=False,full_pipeline_generated_candidate_is_not_gold_reference=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=2);a=p.parse_args()
    if a.phase=='prepare':prepare()
    else:
        import systems.b164_cheap_first_native.grade as shared
        shared.HERE=HERE;shared.judge(a)
