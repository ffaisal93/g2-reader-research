"""Validate stronger cheap controls on development; confirmation stays separate."""
import argparse,json,os
import numpy as np
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
from systems.b178_solver_prefill_value.data import ROOT,SOURCE,quality,KEYS
from systems.b187_single_call_calibration.run import HERE,ARMS

def prepare():
    paths=sorted((HERE/'records/q35').glob('*.json'));assert len(paths)==128
    gold={r['question_id']:r for r in read(SOURCE/'splits/calibration/diagnostic.jsonl')};jobs={};mapping={}
    for p in paths:
        r=json.loads(p.read_text());g=gold[r['id']]
        for arm,v in r['arms'].items():
            uid=key(r['id'],v['answer']);jobs[uid]=dict(uid=uid,id=r['id'],question=g['question'],reference=g['reference_answer'],draft=v['answer']);mapping[arm+'::'+r['id']]=uid
    banks=[SOURCE/'teacher/primary']+[ROOT/'experiments'/x/'teacher/primary' for x in ['b158_native_continuation_value','b164_cheap_first_native']]
    for uid in jobs:
        dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        for bank in banks:
            old=bank/(uid+'.json')
            if old.exists():
                if not dest.exists():os.link(old,dest)
                break
    write(HERE/'teacher/primary_inputs.jsonl',sorted(jobs.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[])
    atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(questions=128,unique_candidates=len(jobs),method_blind=True,calibration_only=True,no_confirmation_outcomes_used=True))

def report():
    rows=[json.loads(p.read_text()) for p in sorted((HERE/'records/q35').glob('*.json'))];assert len(rows)==128
    m=json.loads((HERE/'teacher/MAP.json').read_text());baseline=np.asarray([quality('q35',r['id'],'calibration')[1] for r in rows]);scores={};observed=[]
    inputs={r['id']:r for r in read(SOURCE/'splits/calibration/generation.jsonl')}
    for arm in ARMS:
        v=np.asarray([[int(json.loads((HERE/'teacher/primary'/(m[arm+'::'+r['id']]+'.json')).read_text())['judge'][k]) for k in KEYS] for r in rows]);d=v-baseline
        scores[arm]=dict(primary_percent=dict(zip(KEYS,(100*v.mean(0)).tolist())),delta_pp=dict(zip(KEYS,(100*d.mean(0)).tolist())),gains=(d>0).sum(0).tolist(),harms=(d<0).sum(0).tolist(),mean_gpu_seconds=float(np.mean([r['arms'][arm]['generation_gpu_seconds'] for r in rows])),all_three_point_nondecreasing=bool((d.sum(0)>=0).all()),strata={})
        for st in sorted({inputs[r['id']]['stratum'] for r in rows}):
            ids=[i for i,r in enumerate(rows) if inputs[r['id']]['stratum']==st];scores[arm]['strata'][st]=dict(n=len(ids),primary_percent=(100*v[ids].mean(0)).tolist(),reference_percent=(100*baseline[ids].mean(0)).tolist())
    atomic(HERE/'RESULTS.json',dict(family='q35',questions=128,reference_primary_percent=dict(zip(KEYS,(100*baseline.mean(0)).tolist())),methods=scores,calibration_only=True,no_confirmation_outcomes_used=True,matched_full_DAG_timing_not_done=True,verified_cost_quality_success=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);a=p.parse_args()
    if a.phase=='prepare':prepare()
    elif a.phase=='report':report()
    else:
        import systems.b164_cheap_first_native.grade as shared
        shared.HERE=HERE;shared.judge(a)
