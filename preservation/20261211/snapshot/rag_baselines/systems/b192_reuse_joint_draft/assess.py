"""Pilot screening on FIT only, independent of confirmation outcomes."""
import argparse,json,os,time
import numpy as np
from systems.b192_reuse_joint_draft.run import HERE,ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
KEYS=['correct','factually_correct','complete']
def prepare():
    gold={r['question_id']:r for r in read(SOURCE/'splits/fit/diagnostic.jsonl')};req={};mapping={}
    for f in ['q3','q35']:
        rows=[json.loads(p.read_text()) for p in (HERE/'records'/f).glob('*.json')];assert len(rows)==32 and all('answer' in r for r in rows)
        for r in rows:
            for arm,field in [('joint','joint_answer'),('full','full_answer'),('reuse','answer')]:
                uid=key(r['id'],r[field]);g=gold[r['id']];req[uid]=dict(uid=uid,id=r['id'],question=g['question'],reference=g['reference_answer'],draft=r[field]);mapping[f+'::'+arm+'::'+r['id']]=uid
    for uid in req:
        src=ROOT/'experiments/b191_joint_first_value/teacher/primary'/(uid+'.json');dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        if src.exists() and not dest.exists():os.link(src,dest)
    write(HERE/'teacher/primary_inputs.jsonl',sorted(req.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(training_only=True,questions_each=32,confirmation_used=False))
def report():
    mapping=json.loads((HERE/'teacher/MAP.json').read_text());out={}
    for f in ['q3','q35']:
        ids=sorted(json.loads(p.read_text())['id'] for p in (HERE/'records'/f).glob('*.json'));scores={}
        for arm in ['joint','full','reuse']:
            scores[arm]=np.array([[int(json.loads((HERE/'teacher/primary'/(mapping[f+'::'+arm+'::'+q]+'.json')).read_text())['judge'][k]) for k in KEYS] for q in ids])
        out[f]=dict(percent={a:dict(zip(KEYS,(100*v.mean(0)).tolist())) for a,v in scores.items()},reuse_vs_joint_delta_counts=(scores['reuse']-scores['joint']).sum(0).tolist(),reuse_vs_joint_gains=((scores['reuse']-scores['joint'])>0).sum(0).tolist(),reuse_vs_joint_harms=((scores['reuse']-scores['joint'])<0).sum(0).tolist())
    atomic(HERE/'RESULTS.json',dict(training_only=True,confirmation_used=False,families=out,not_a_cost_quality_success_claim=True))
def workflow():
    from systems.b159_native_refinement_value.workflow import queue,submit
    while True:
        records=[json.loads(p.read_text()) for f in ['q3','q35'] for p in (HERE/'records'/f).glob('*.json')]
        if len(records)==64 and all('answer' in r for r in records):break
        time.sleep(25)
    prepare();template=(ROOT/'experiments/b181_answer_evidence_boundary/frontier/grade.sbatch').read_text().replace('b181_answer_evidence_boundary','b192_reuse_joint_draft').replace('answer-evidence-fit-grades','reuse-joint-training-grades').replace('systems.b192_reuse_joint_draft.grade','systems.b192_reuse_joint_draft.assess');(HERE/'frontier/grade.sbatch').write_text(template)
    j=None
    while j is None:
        j=submit(str(HERE/'frontier/grade.sbatch'),[0])
        if j:atomic(HERE/'GRADE_JOB.json',dict(job=j))
        else:time.sleep(25)
    while True:
        req=read(HERE/'teacher/primary_inputs.jsonl')
        if all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in req):report();return
        time.sleep(25)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report','workflow']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);a=p.parse_args()
    if a.phase=='judge':
        import systems.b164_cheap_first_native.grade as shared
        shared.HERE=HERE;shared.judge(a)
    else:globals()[a.phase]()
