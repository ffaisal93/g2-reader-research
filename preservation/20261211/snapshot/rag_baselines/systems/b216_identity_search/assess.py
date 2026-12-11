"""Anonymous FIT32 comparison, reusing exact question/answer annotations."""
import argparse,json,os,time
import numpy as np
from systems.b216_identity_search.run import HERE,ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
KEYS=['correct','factually_correct','complete']
NEW=['direct_locate'];ARMS=['joint','four_role','all5_ground']+NEW

def prepare():
    gold={r['question_id']:r for r in read(SOURCE/'splits/fit/diagnostic.jsonl')};requests={};mapping={}
    for family in ['q3','q35']:
        paths=list((HERE/'records'/family).glob('*.json'));assert len(paths)==32
        for p in paths:
            r=json.loads(p.read_text());assert len(r['arms'])==1;g=gold[r['id']]
            previous=json.loads((ROOT/'experiments/b202_planned_source_refiner/records'/family/p.name).read_text())
            answers={a:r['arms'][a]['answer'] for a in NEW};answers.update(joint=r['joint_answer'],four_role=r['four_role_answer'],all5_ground=previous['arms']['all_pages_ground']['answer'])
            for arm,text in answers.items():
                uid=key(r['id'],text);requests[uid]=dict(uid=uid,id=r['id'],question=g['question'],reference=g['reference_answer'],draft=text);mapping[family+'::'+arm+'::'+r['id']]=uid
    for uid in requests:
        dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        for name in ['b210_direct_localization','b207_grounding_granularity','b202_planned_source_refiner','b195_direct_source_editor','b194_joint_reuse_value','b192_reuse_joint_draft','b191_joint_first_value']:
            src=ROOT/'experiments'/name/'teacher/primary'/(uid+'.json')
            if src.exists():
                if not dest.exists():os.link(src,dest)
                break
    write(HERE/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(training_only=True,questions_each=32,confirmation_used=False))

def report():
    mapping=json.loads((HERE/'teacher/MAP.json').read_text());out={}
    for family in ['q3','q35']:
        records=[json.loads(p.read_text()) for p in (HERE/'records'/family).glob('*.json')];ids=sorted(r['id'] for r in records);scores={}
        for arm in ARMS:scores[arm]=np.array([[int(json.loads((HERE/'teacher/primary'/(mapping[family+'::'+arm+'::'+q]+'.json')).read_text())['judge'][k]) for k in KEYS] for q in ids])
        out[family]=dict(percent={a:dict(zip(KEYS,(100*v.mean(0)).tolist())) for a,v in scores.items()},delta_vs_four_role_counts={a:(v-scores['four_role']).sum(0).tolist() for a,v in scores.items()},delta_vs_joint_counts={a:(v-scores['joint']).sum(0).tolist() for a,v in scores.items()})
    atomic(HERE/'RESULTS.json',dict(training_only=True,confirmation_used=False,families=out,pilot_panel_reused_for_multiple_development_tests=True,not_a_measured_cost_quality_success_claim=True))

def workflow():
    from systems.b159_native_refinement_value.workflow import submit
    while True:
        records=[json.loads(p.read_text()) for f in ['q3','q35'] for p in (HERE/'records'/f).glob('*.json')]
        if len(records)==64 and all(len(r['arms'])==1 for r in records):break
        time.sleep(25)
    prepare()
    if all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in read(HERE/'teacher/primary_inputs.jsonl')):report();return
    template=(ROOT/'experiments/b195_direct_source_editor/frontier/grade.sbatch').read_text().replace('b195_direct_source_editor','b216_identity_search').replace('direct-source-fit-grades','fused-refinement-fit-grades');(HERE/'frontier/grade.sbatch').write_text(template)
    job=json.loads((HERE/'GRADE_JOB.json').read_text())['job'] if (HERE/'GRADE_JOB.json').exists() else None
    while job is None:
        job=submit(str(HERE/'frontier/grade.sbatch'),[0])
        if job:atomic(HERE/'GRADE_JOB.json',dict(job=job))
        else:time.sleep(25)
    while not all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in read(HERE/'teacher/primary_inputs.jsonl')):time.sleep(25)
    report()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report','workflow']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);a=p.parse_args()
    if a.phase=='judge':
        import systems.b164_cheap_first_native.grade as shared
        shared.HERE=HERE;shared.judge(a)
    else:globals()[a.phase]()
