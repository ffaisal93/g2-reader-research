"""Anonymous grades for cheap candidates; full-program outcomes stay frozen."""
import argparse,json,os,time
from types import SimpleNamespace
from systems.b164_cheap_first_native.collect import HERE,SOURCE,ROOT
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key

def prepare():
    requests={};mapping={}
    for split,n in [('fit',512),('calibration',128)]:
        gold={r['question_id']:r for r in read(SOURCE/'splits'/split/'diagnostic.jsonl')}
        for family in ['q3','q35','gemma4_e4b']:
            files=list((HERE/'candidates'/split/family).glob('*.json'));assert len(files)==n
            for path in files:
                r=json.loads(path.read_text());g=gold[r['id']];uid=key(r['id'],r['answer'])
                requests[uid]=dict(uid=uid,id=r['id'],question=g['question'],draft=r['answer'],reference=g['reference_answer'])
                mapping[split+'::'+family+'::'+r['id']]=uid
    banks=[SOURCE/'teacher/primary']+[ROOT/'experiments'/name/'teacher/primary' for name in ['b159_native_refinement_value','b158_native_continuation_value','b162_answer_boundary_pilot']]
    for uid in requests:
        dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        for bank in banks:
            prior=bank/(uid+'.json')
            if prior.exists() and not dest.exists():os.link(prior,dest);break
    write(HERE/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[])
    atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(unique_candidates=len(requests),fit_questions=512,calibration_questions=128,
        confirmation_used=False,exact_question_answer_grade_reuse_only=True,anonymous_model_and_method=True,
        calibration_grades_reserved_for_thresholds_not_weight_updates=True))

def judge(a):
    import systems.b156_native_source_clean_policy.teacher as original
    original.HERE=HERE
    rows=read(HERE/'teacher/primary_inputs.jsonl')
    rows=rows[a.shard_index::a.num_shards]+[r for i,r in enumerate(rows) if i%a.num_shards!=a.shard_index]
    batch_index=0
    while True:
        chosen=[];claims=[]
        for r in rows:
            if (HERE/'teacher/primary'/(r['uid']+'.json')).exists():continue
            claim=HERE/'teacher/claims'/r['uid'];claim.parent.mkdir(parents=True,exist_ok=True)
            try:claim.mkdir()
            except FileExistsError:continue
            atomic(claim/'owner.json',dict(job=os.environ.get('SLURM_JOB_ID'),pid=os.getpid()))
            chosen.append(r);claims.append(claim)
            if len(chosen)==64:break
        if not chosen:break
        tag='_work_'+str(os.environ.get('SLURM_JOB_ID','local'))+'_'+str(a.shard_index)+'_'+str(batch_index)
        write(HERE/'teacher'/('primary_inputs'+tag+'.jsonl'),chosen);write(HERE/'teacher'/('support_inputs'+tag+'.jsonl'),[])
        try:
            original.judge(SimpleNamespace(endpoint='http://127.0.0.1:8000/v1/chat/completions',shard_index=0,num_shards=1,input_tag=tag,span_preflight=False))
        finally:
            for claim in claims:(claim/'owner.json').unlink(missing_ok=True);claim.rmdir()
        print(json.dumps(dict(claimed_batch_completed=len(chosen),batch=batch_index)),flush=True);batch_index+=1

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=2);a=p.parse_args()
    if a.phase=='prepare':prepare()
    else:judge(a)
