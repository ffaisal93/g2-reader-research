"""Exact-answer, method-blind offline grading of the fixed FIT pilot."""
import argparse, json, os
import numpy as np
from systems.b177_role_boundary_pipeline.run import HERE, ROOT, SOURCE
from systems.b156_native_source_clean_policy.native import read, write, atomic
from systems.b138_state_aware_cascade.canonical import key

ARMS=['original','answer_first_complete','answer_bearing_only']
KEYS=['correct','factually_correct','complete']


def prepare():
    gold={r['question_id']:r for r in read(SOURCE/'splits/fit/diagnostic.jsonl')};jobs={};mapping={}
    for family in ['q3','q35','gemma4_e4b']:
        paths=list((HERE/'records'/family).glob('*.json'));assert len(paths)==32
        for path in paths:
            r=json.loads(path.read_text());g=gold[r['id']]
            assert r['original_solver_answer_parity'] and r['all_solver_warmup_parity'],(family,r['id'])
            for arm in ARMS:
                text=r['arms'][arm]['answer'];uid=key(r['id'],text)
                jobs[uid]=dict(uid=uid,id=r['id'],question=g['question'],draft=text,reference=g['reference_answer'])
                mapping[family+'::'+arm+'::'+r['id']]=uid
    bank=ROOT/'experiments/b159_native_refinement_value/teacher/primary'
    for uid in jobs:
        old=bank/(uid+'.json');dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        if old.exists() and not dest.exists():os.link(old,dest)
    write(HERE/'teacher/primary_inputs.jsonl',sorted(jobs.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[])
    atomic(HERE/'teacher/MAP.json',mapping)
    atomic(HERE/'teacher/PREPARATION.json',dict(unique_candidates=len(jobs),method_blind=True,fit_only=True,confirmation_used=False))


def report():
    mapping=json.loads((HERE/'teacher/MAP.json').read_text());models={}
    for family in ['q3','q35','gemma4_e4b']:
        records=[json.loads(p.read_text()) for p in sorted((HERE/'records'/family).glob('*.json'))]
        assert len(records)==32;scores={};arms={}
        for arm in ARMS:
            vectors=[]
            for r in records:
                j=json.loads((HERE/'teacher/primary'/(mapping[family+'::'+arm+'::'+r['id']]+'.json')).read_text())['judge']
                vectors.append([int(j[k]) if r['arms'][arm]['answer'].strip() else 0 for k in KEYS])
            scores[arm]=np.asarray(vectors);mean=100*scores[arm].mean(0)
            arms[arm]=dict(strict=mean[0],factual=mean[1],complete=mean[2],
                solver_gpu_seconds=float(np.mean([r['arms'][arm]['generation']['generation_gpu_seconds'] for r in records])))
        delta=scores['answer_bearing_only']-scores['original']
        boundary_mean=float(np.mean([r['text_stage']['boundary']['generation_gpu_seconds'] for r in records]))
        models[family]=dict(n=32,arms=arms,quality_delta_counts=delta.sum(0).tolist(),
            gains=(delta>0).sum(0).tolist(),harms=(delta<0).sum(0).tolist(),boundary_text_mean_gpu_seconds=boundary_mean,
            all_three_quality_point_estimates_nondecreasing=bool((delta.sum(0)>=0).all()))
    atomic(HERE/'RESULTS.json',dict(models=models,fit_only=True,confirmation_used=False,quality_cost_success_demonstrated=False,
        scope='Text-stage replacement and downstream solver pilot, not actual full-program timing or independent confirmation.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);a=p.parse_args()
    if a.phase=='prepare':prepare()
    elif a.phase=='report':report()
    else:
        import systems.b164_cheap_first_native.grade as shared
        shared.HERE=HERE;shared.judge(a)
