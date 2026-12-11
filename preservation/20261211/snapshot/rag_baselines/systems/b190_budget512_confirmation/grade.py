"""Assess a frozen independent run; no thresholds or weights updated here."""
import argparse,hashlib,json
import numpy as np
from systems.b190_budget512_confirmation.data import HERE,ROOT,SOURCE,KEYS
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key

def prepare():
    paths=sorted((HERE/'confirmation_serving/q3').glob('*.json'));assert len(paths)==200
    gold={r['question_id']:r for r in read(SOURCE/'splits/confirmation/diagnostic.jsonl')};jobs={};mapping={}
    for p in paths:
        r=json.loads(p.read_text());assert all(r['checks'].values())
        for mode,v in r['modes'].items():
            uid=key(r['id'],v['answer']);g=gold[r['id']];jobs[uid]=dict(uid=uid,id=r['id'],question=g['question'],reference=g['reference_answer'],draft=v['answer']);mapping[mode+'::'+r['id']]=uid
    # Reuse only exact question+answer annotations, never a route label.
    import os
    for uid in jobs:
        dest=HERE/'confirmation_assessment/teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        old=ROOT/'experiments/b178_solver_prefill_value/confirmation_assessment/teacher/primary'/(uid+'.json')
        if old.exists() and not dest.exists():os.link(old,dest)
    write(HERE/'confirmation_assessment/teacher/primary_inputs.jsonl',sorted(jobs.values(),key=lambda r:r['uid']));write(HERE/'confirmation_assessment/teacher/support_inputs.jsonl',[])
    atomic(HERE/'confirmation_assessment/teacher/MAP.json',mapping);atomic(HERE/'confirmation_assessment/teacher/PREPARATION.json',dict(unique_candidates=len(jobs),independent_confirmation=True,no_weight_or_threshold_updates=True,method_blind=True))

def report():
    rows=[json.loads(p.read_text()) for p in sorted((HERE/'confirmation_serving/q3').glob('*.json'))];assert len(rows)==200
    mapping=json.loads((HERE/'confirmation_assessment/teacher/MAP.json').read_text());freeze=json.loads((HERE/'frozen/FINAL_FREEZE.json').read_text());assert len({r['id'] for r in rows})==200
    assert all(all(r['checks'].values()) and r['head_sha256']==freeze['head_sha256'] for r in rows)
    precedence=sum(r['order'].index('always_reference')<r['order'].index('adaptive') for r in rows);assert precedence==100
    scores={}
    for mode in freeze['confirmation_modes']:
        values=[]
        for r in rows:
            j=json.loads((HERE/'confirmation_assessment/teacher/primary'/(mapping[mode+'::'+r['id']]+'.json')).read_text())['judge'];values.append([int(j[k]) for k in KEYS])
        scores[mode]=np.asarray(values)
    groups=sorted({r['source_group_id'] for r in rows});indices={g:[i for i,r in enumerate(rows) if r['source_group_id']==g] for g in groups};rng=np.random.default_rng(17820020261031)
    boot=[np.concatenate([indices[groups[i]] for i in rng.integers(len(groups),size=len(groups))]) for _ in range(4000)]
    costs={m:np.asarray([r['modes'][m]['gpu_seconds'] for r in rows]) for m in scores};lats={m:np.asarray([r['modes'][m]['response_seconds'] for r in rows]) for m in scores};out={}
    for m in scores:
        delta=scores[m]-scores['always_reference'];gpu=costs[m];base=costs['always_reference'];lat=lats[m];blat=lats['always_reference']
        out[m]=dict(primary_percent=dict(zip(KEYS,(100*scores[m].mean(0)).tolist())),primary_delta_pp=dict(zip(KEYS,(100*delta.mean(0)).tolist())),
            primary_delta_cluster95_pp={k:np.percentile([100*delta[ix,j].mean() for ix in boot],[2.5,97.5]).tolist() for j,k in enumerate(KEYS)},
            gains=(delta>0).sum(0).tolist(),harms=(delta<0).sum(0).tolist(),mean_gpu_seconds=float(gpu.mean()),mean_response_seconds=float(lat.mean()),
            gpu_saving_percent=float(100*(1-gpu.sum()/base.sum())),gpu_saving_cluster95=np.percentile([100*(1-gpu[ix].sum()/base[ix].sum()) for ix in boot],[2.5,97.5]).tolist(),
            latency_saving_percent=float(100*(1-lat.sum()/blat.sum())),latency_saving_cluster95=np.percentile([100*(1-lat[ix].sum()/blat[ix].sum()) for ix in boot],[2.5,97.5]).tolist())
    from systems.b178_solver_prefill_value.cost_uncertainty import by_host
    hardware=by_host(rows,list(out))
    a=out['adaptive'];point=all(v>=-1 for v in a['primary_delta_pp'].values()) and a['gpu_saving_percent']>=5 and a['gpu_saving_cluster95'][0]>0 and a['latency_saving_cluster95'][0]>0
    population=all(v[0]>=-1 for v in a['primary_delta_cluster95_pp'].values())
    atomic(HERE/'INDEPENDENT_CONFIRMATION_REPORT.json',dict(family='q3',questions=200,source_groups=len(groups),accepted=sum(r['accepted'] for r in rows),all_parity_pass=True,reference_first=precedence,methods=out,
        hardware_cluster_sensitivity=hardware,independent_point_quality_cost_criterion_pass=bool(point),population_1pp_quality_nondegradation_ci_pass=bool(population),blinded_confirmation_sensitivity_still_required=True,
        verified_cost_and_quality_success=False,final_policy_frozen_before_first_confirmation_answer=True,online_teacher=False,scope='Native source-disjoint cost study, not original full VisDoM benchmark; active warmed generation cost, not billed allocation or throughput.'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);a=p.parse_args()
    if a.phase=='prepare':prepare()
    elif a.phase=='report':report()
    else:
        import systems.b164_cheap_first_native.grade as shared
        # Shared grader expects HERE/teacher. Parent redirects to this isolated
        # bank; its inputs are copied there before submitting the grader.
        shared.HERE=HERE/'confirmation_assessment';shared.judge(a)
