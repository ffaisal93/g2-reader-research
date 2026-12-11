"""Anonymous primary outcomes for a fixed training-only retrieval/format pilot."""
import argparse,json,os
from types import SimpleNamespace
import numpy as np
from systems.b168_visual_aligned_text_pilot.run import HERE,SOURCE,ROOT,ARMS
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
KEYS=['correct','factually_correct','complete']

def prepare():
    gold={r['question_id']:r for r in read(SOURCE/'splits/fit/diagnostic.jsonl')};jobs={};mapping={}
    for family in ['q3','q35','gemma4_e4b']:
        files=list((HERE/'records'/family).glob('*.json'));assert len(files)==32
        for path in files:
            r=json.loads(path.read_text());g=gold[r['id']]
            assert r['global_boundary_cache_parity'] and all(r['warmup_answer_parity'].values())
            for arm in ARMS:
                answer=r['arms'][arm]['answer'];uid=key(r['id'],answer)
                jobs[uid]=dict(uid=uid,id=r['id'],question=g['question'],draft=answer,reference=g['reference_answer'])
                mapping[family+'::'+arm+'::'+r['id']]=uid
    banks=[SOURCE/'teacher/primary']+[ROOT/'experiments'/n/'teacher/primary' for n in ['b164_cheap_first_native','b159_native_refinement_value','b167_visual_answer_boundary','b162_answer_boundary_pilot']]
    for uid in jobs:
        dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        for bank in banks:
            prior=bank/(uid+'.json')
            if prior.exists() and not dest.exists():os.link(prior,dest);break
    write(HERE/'teacher/primary_inputs.jsonl',sorted(jobs.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[])
    atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(fit_only=True,anonymous=True,unique_candidates=len(jobs),same_fixed32_questions=True,source_alignment_labels_hidden_from_judge=True))

def report():
    mapping=json.loads((HERE/'teacher/MAP.json').read_text());models={}
    for family in ['q3','q35','gemma4_e4b']:
        records=[json.loads(p.read_text()) for p in sorted((HERE/'records'/family).glob('*.json'))];assert len(records)==32
        out={};scores={}
        for arm in ARMS:
            vectors=[]
            for r in records:
                uid=mapping[family+'::'+arm+'::'+r['id']];v=json.loads((HERE/'teacher/primary'/(uid+'.json')).read_text())['judge']
                vectors.append([int(v[k]) if r['arms'][arm]['answer'].strip() else 0 for k in KEYS])
            scores[arm]=np.asarray(vectors);m=100*scores[arm].mean(0)
            out[arm]=dict(strict=float(m[0]),factual=float(m[1]),complete=float(m[2]),average=float(m.mean()),
                gpu_seconds=float(np.mean([r['arms'][arm]['generation']['generation_gpu_seconds'] for r in records])),
                response_seconds=float(np.mean([r['arms'][arm]['response_seconds'] for r in records])),
                nonempty=sum(bool(r['arms'][arm]['answer'].strip()) for r in records))
        comparisons={}
        for format in ['boundary','direct']:
            d=scores['aligned_'+format]-scores['global_'+format]
            comparisons[format]=dict(delta_counts=d.sum(0).tolist(),delta_pp=(100*d.mean(0)).tolist(),gains=(d>0).sum(0).tolist(),harms=(d<0).sum(0).tolist(),all_three_point_metrics_nondecreasing=bool((d.sum(0)>=0).all()))
        models[family]=dict(n=32,arms=out,alignment_comparisons=comparisons)
    atomic(HERE/'RESULTS.json',dict(models=models,fit_only=True,confirmation_used=False,success_demonstrated=False,
        scope='Source-alignment crossed with reader format on the pre-existing fixed FIT panel. Stage costs exclude common retrieval/ingestion; no pipeline or classifier success claimed.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);a=p.parse_args()
    if a.phase=='prepare':prepare()
    elif a.phase=='report':report()
    else:
        import systems.b164_cheap_first_native.grade as shared
        shared.HERE=HERE;shared.judge(a)
