"""Measured paired costs; exact-answer canonical primary outcomes; source-cluster CIs."""
import hashlib,json
import numpy as np
from systems.b178_solver_prefill_value.data import SOURCE,ROOT,KEYS,quality
HERE=ROOT/'experiments/b186_marginal_metric_value'
from systems.b156_native_source_clean_policy.native import atomic,read
from systems.b138_state_aware_cascade.canonical import key

def main():
    rows=[json.loads(p.read_text()) for p in sorted((HERE/'calibration_serving/q35').glob('*.json'))];assert len(rows)==128
    expected={r['id'] for r in read(SOURCE/'splits/calibration/generation.jsonl')};assert {r['id'] for r in rows}==expected
    head=hashlib.sha256((HERE/'calibrated/q35/selected.json').read_bytes()).hexdigest()
    grades={};unknown=[];precedence=0
    banks=[SOURCE/'teacher/primary']+[ROOT/'experiments'/n/'teacher/primary' for n in ['b158_native_continuation_value','b164_cheap_first_native']]
    for r in rows:
        assert all(r['checks'].values()),r['id'];assert r['head_sha256']==head
        precedence+=r['order'].index('always_reference')<r['order'].index('adaptive')
        before,after=quality('q35',r['id'],'calibration')
        grades.setdefault('always_reference',[]).append(after);grades.setdefault('adaptive',[]).append(before if r['accepted'] else after)
        for mode in ['root_only','cheap_text']:
            uid=key(r['id'],r['modes'][mode]['answer']);found=None
            for bank in banks:
                p=bank/(uid+'.json')
                if p.exists():j=json.loads(p.read_text())['judge'];found=[int(j[k]) for k in KEYS];break
            if found is None:unknown.append(dict(id=r['id'],mode=mode,uid=uid))
            grades.setdefault(mode,[]).append(found)
    assert precedence==64,precedence
    clusters=sorted({r['source_group_id'] for r in rows});idx={g:[i for i,r in enumerate(rows) if r['source_group_id']==g] for g in clusters};rng=np.random.default_rng(17820261031)
    boot=[np.concatenate([idx[clusters[i]] for i in rng.integers(len(clusters),size=len(clusters))]) for _ in range(4000)]
    base=np.array([r['modes']['always_reference']['gpu_seconds'] for r in rows]);latbase=np.array([r['modes']['always_reference']['response_seconds'] for r in rows]);out={}
    for mode,vs in grades.items():
        gpu=np.array([r['modes'][mode]['gpu_seconds'] for r in rows]);lat=np.array([r['modes'][mode]['response_seconds'] for r in rows]);valid=all(v is not None for v in vs)
        score=np.asarray(vs,dtype=float) if valid else None
        delta=score-np.asarray(grades['always_reference']) if valid else None
        out[mode]=dict(mean_gpu_seconds=float(gpu.mean()),mean_response_seconds=float(lat.mean()),gpu_saving_percent=float(100*(1-gpu.sum()/base.sum())),
            gpu_saving_cluster95=np.percentile([100*(1-gpu[ix].sum()/base[ix].sum()) for ix in boot],[2.5,97.5]).tolist(),
            latency_saving_percent=float(100*(1-lat.sum()/latbase.sum())),latency_saving_cluster95=np.percentile([100*(1-lat[ix].sum()/latbase[ix].sum()) for ix in boot],[2.5,97.5]).tolist(),
            primary_percent=dict(zip(KEYS,(100*score.mean(0)).tolist())) if valid else None,
            primary_delta_pp=dict(zip(KEYS,(100*delta.mean(0)).tolist())) if valid else None,
            primary_delta_cluster95_pp={k:np.percentile([100*delta[ix,j].mean() for ix in boot],[2.5,97.5]).tolist() for j,k in enumerate(KEYS)} if valid else None)
    from systems.b178_solver_prefill_value.cost_uncertainty import by_host
    hardware=by_host(rows,list(out))
    adaptive=out['adaptive'];passed=all(v>=-1 for v in adaptive['primary_delta_pp'].values()) and adaptive['gpu_saving_percent']>=5 and adaptive['gpu_saving_cluster95'][0]>0 and adaptive['latency_saving_cluster95'][0]>0
    atomic(HERE/'MEASURED_CALIBRATION_REPORT.json',dict(family='q35',questions=128,source_clusters=len(clusters),accepted=sum(r['accepted'] for r in rows),all_parity_checks_pass=True,reference_first=precedence,methods=out,unknown_control_grades=unknown,
        hardware_cluster_sensitivity=hardware,development_point_quality_cost_criterion_pass=bool(passed),population_quality_nondegradation_proven=False,blinded_paired_sensitivity_done=False,independent_confirmation_done=False,verified_cost_and_quality_success=False,
        timing_scope='Warmed steady-state active generation GPU seconds and response latency, two resident replicas. Excludes load, warmup, billed idle GPU time, energy and throughput.',bootstrap_source_clusters=4000,confirmation_used=False))
if __name__=='__main__':main()
