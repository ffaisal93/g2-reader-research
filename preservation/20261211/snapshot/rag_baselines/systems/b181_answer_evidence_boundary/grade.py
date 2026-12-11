"""Method-blind final-answer assessment; reuse only exact-answer judgments."""
import argparse,json,os
import numpy as np
from systems.b181_answer_evidence_boundary.run import HERE,ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
FAMILIES=['q3','gemma4_e4b'];KEYS=['correct','factually_correct','complete']


def prepare():
    gold={r['question_id']:r for r in read(SOURCE/'splits/fit/diagnostic.jsonl')};jobs={};mapping={}
    for family in FAMILIES:
        paths=list((HERE/'records'/family).glob('*.json'));assert len(paths)==32
        for path in paths:
            r=json.loads(path.read_text());old=json.loads((ROOT/'experiments/b177_role_boundary_pipeline/records'/family/path.name).read_text())
            answers={k:v['answer'] for k,v in old['arms'].items()};answers['answer_and_evidence']=r['answer']
            for arm,text in answers.items():
                uid=key(r['id'],text);jobs[uid]=dict(uid=uid,id=r['id'],question=gold[r['id']]['question'],draft=text,reference=gold[r['id']]['reference_answer'])
                mapping[family+'::'+arm+'::'+r['id']]=uid
    for uid in jobs:
        old=ROOT/'experiments/b177_role_boundary_pipeline/teacher/primary'/(uid+'.json');dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        if old.exists() and not dest.exists():os.link(old,dest)
    write(HERE/'teacher/primary_inputs.jsonl',sorted(jobs.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[])
    atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(fit_only=True,method_blind=True,unique_candidates=len(jobs)))


def report():
    mapping=json.loads((HERE/'teacher/MAP.json').read_text());models={}
    for family in FAMILIES:
        rs=[json.loads(p.read_text()) for p in sorted((HERE/'records'/family).glob('*.json'))];assert len(rs)==32
        scores={};arms={}
        for arm in ['original','answer_first_complete','answer_bearing_only','answer_and_evidence']:
            vectors=[]
            for r in rs:
                j=json.loads((HERE/'teacher/primary'/(mapping[family+'::'+arm+'::'+r['id']]+'.json')).read_text())['judge'];vectors.append([int(j[k]) for k in KEYS])
            scores[arm]=np.asarray(vectors);mean=100*scores[arm].mean(0);arms[arm]=dict(strict=mean[0],factual=mean[1],complete=mean[2])
        d=scores['answer_and_evidence']-scores['original']
        costs={k:float(np.mean([r['text'][k]['generation_gpu_seconds'] for r in rs])) for k in ['full_answer_first','answer_and_evidence']}
        models[family]=dict(arms=arms,quality_delta_counts=d.sum(0).tolist(),gains=(d>0).sum(0).tolist(),harms=(d<0).sum(0).tolist(),
            paired_text_stage_mean_gpu_seconds=costs,paired_text_stage_saving_percent=100*(1-costs['answer_and_evidence']/costs['full_answer_first']),
            point_quality_nondecreasing=bool((d.sum(0)>=0).all()),text_answer_identity_cases=sum(r['text_answer_identity'] for r in rs))
    atomic(HERE/'RESULTS.json',dict(models=models,fit_only=True,confirmation_used=False,whole_program_timing_still_required=True,quality_cost_success=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);a=p.parse_args()
    if a.phase=='prepare':prepare()
    elif a.phase=='report':report()
    else:
        import systems.b164_cheap_first_native.grade as shared
        shared.HERE=HERE;shared.judge(a)
