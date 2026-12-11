"""Source-editor pilot grades; no confirmation data is read."""
import argparse,json,os,time
import numpy as np
from systems.b195_direct_source_editor.run import HERE,ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
KEYS=['correct','factually_correct','complete'];ARMS=['joint','four_role','source_editor','source_editor_keep']
def prepare():
    gold={r['question_id']:r for r in read(SOURCE/'splits/fit/diagnostic.jsonl')};requests={};mapping={}
    for f in ['q3','q35']:
        paths=list((HERE/'records'/f).glob('*.json'));assert len(paths)==32
        for p in paths:
            r=json.loads(p.read_text());assert len(r['arms'])==2;g=gold[r['id']];answers={a:r['arms'][a]['answer'] for a in ARMS[2:]};answers.update(joint=r['joint_answer'],four_role=r['four_role_answer'])
            for a,text in answers.items():
                uid=key(r['id'],text);requests[uid]=dict(uid=uid,id=r['id'],question=g['question'],reference=g['reference_answer'],draft=text);mapping[f+'::'+a+'::'+r['id']]=uid
    for uid in requests:
        dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        for experiment in ['b194_joint_reuse_value','b192_reuse_joint_draft','b191_joint_first_value']:
            src=ROOT/'experiments'/experiment/'teacher/primary'/(uid+'.json')
            if src.exists():
                if not dest.exists():os.link(src,dest)
                break
    write(HERE/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(training_only=True,questions_each=32,confirmation_used=False))
def report():
    mapping=json.loads((HERE/'teacher/MAP.json').read_text());out={}
    for f in ['q3','q35']:
        records=[json.loads(p.read_text()) for p in (HERE/'records'/f).glob('*.json')];ids=sorted(r['id'] for r in records);scores={}
        for a in ARMS:scores[a]=np.array([[int(json.loads((HERE/'teacher/primary'/(mapping[f+'::'+a+'::'+q]+'.json')).read_text())['judge'][k]) for k in KEYS] for q in ids])
        out[f]=dict(percent={a:dict(zip(KEYS,(100*v.mean(0)).tolist())) for a,v in scores.items()},delta_vs_joint_counts={a:(v-scores['joint']).sum(0).tolist() for a,v in scores.items()},keep_selected=sum(r['arms']['source_editor_keep']['keep_selected'] for r in records),cold_generation_gpu_means={a:float(np.mean([r['arms'][a]['generation']['generation_gpu_seconds'] for r in records])) for a in ARMS[2:]})
    atomic(HERE/'RESULTS.json',dict(training_only=True,confirmation_used=False,families=out,not_a_measured_cost_quality_success_claim=True))
def workflow():
    from systems.b159_native_refinement_value.workflow import submit,queue
    while True:
        rs=[json.loads(p.read_text()) for f in ['q3','q35'] for p in (HERE/'records'/f).glob('*.json')]
        if len(rs)==64 and all(len(r['arms'])==2 for r in rs):break
        time.sleep(25)
    prepare();template=(ROOT/'experiments/b181_answer_evidence_boundary/frontier/grade.sbatch').read_text().replace('b181_answer_evidence_boundary','b195_direct_source_editor').replace('answer-evidence-fit-grades','direct-source-fit-grades').replace('systems.b195_direct_source_editor.grade','systems.b195_direct_source_editor.assess');(HERE/'frontier/grade.sbatch').write_text(template)
    job=None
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
