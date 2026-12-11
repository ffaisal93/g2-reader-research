"""Audit actual conditional serving; paired timings are not token proxies."""
import argparse,json,hashlib
from collections import Counter,defaultdict
import numpy as np
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
HERE=ROOT/'experiments/b317_shared_adaptive_serving'
FAMILIES=['q3','q35','gemma4_e4b']

def intervals(rows,metric,control,groups):
    a=np.array([r['modes']['adaptive'][metric] for r in rows]);b=np.array([r['modes'][control][metric] for r in rows]);unique=sorted(set(groups));clusters=[np.flatnonzero(np.array(groups)==v) for v in unique];rng=np.random.default_rng(317);samples=[]
    if len(unique)<2:return dict(saving_percent=float(100*(1-a.sum()/b.sum())),ci95_percent=None,clusters=len(unique),reason='Fewer than two clusters; interval not identifiable.')
    for _ in range(5000):
        ii=np.concatenate([clusters[k] for k in rng.integers(len(clusters),size=len(clusters))]);samples.append(100*(1-a[ii].sum()/b[ii].sum()))
    return dict(saving_percent=float(100*(1-a.sum()/b.sum())),ci95_percent=np.quantile(samples,[.025,.975]).tolist(),clusters=len(unique),bootstrap_replicates=5000)

def source_components(rows,meta):
    parent=list(range(len(rows)));seen={}
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,r in enumerate(rows):
        m=meta[r['id']]
        for v in m['candidate_pages']+m['policy_chunks']:
            d=str(v.get('document_id',v.get('document',''))).removeprefix('all::');assert d
            if d in seen:parent[find(i)]=find(seen[d])
            else:seen[d]=i
    return [str(find(i)) for i in range(len(rows))]

def main(tag='native',require_complete=False):
    # These expected outcomes are consulted only by the offline report.
    from systems.b304_bounded_portfolio.data import observations
    output={}
    for f in FAMILIES:
        rows=sorted([json.loads(p.read_text()) for p in (HERE/'serving'/tag/f).glob('*.json')],key=lambda r:r['id']);expected=64 if tag=='native' else 8
        if require_complete:assert len(rows)==expected,(f,len(rows),expected)
        if not rows:continue
        assert len({r['id'] for r in rows})==len(rows)
        assert all(all(r['checks'].values()) for r in rows),'A failed parity check invalidates timing-to-quality linkage'
        obs={r['id']:r for r in observations(f)};meta={r['id']:r for r in read(ROOT/'experiments/b292_trained_source_critic/data'/(f+'.jsonl'))};source=source_components(rows,meta);host=[r['host'] for r in rows];quality={};timing={};strata={}
        for mode in ['reference','adaptive','joint']:
            q=[]
            for r in rows:
                index=r['modes'][mode]['route'];o=obs[r['id']];assert r['modes'][mode]['answer']==o['answers'][index];q.append(o['quality'][index])
            quality[mode]=dict(counts=np.array(q).sum(0).tolist(),avg3_percent=float(100*np.mean(q)))
            timing[mode]={k:float(np.mean([r['modes'][mode][k] for r in rows])) for k in ['wall_seconds','gpu_seconds']}
        for control in ['reference','joint']:
            timing['adaptive_vs_'+control]={metric:{'actual_source_component_bootstrap':intervals(rows,metric,control,source),'host_bootstrap':intervals(rows,metric,control,host)} for metric in ['wall_seconds','gpu_seconds']}
        for g in ['prose','figure_or_table','chart']:
            subset=[r for r in rows if ('chart' if meta[r['id']]['curriculum']=='human_chart_train' else meta[r['id']]['stratum'])==g]
            if subset:strata[g]=dict(n=len(subset),counts={mode:np.array([obs[r['id']]['quality'][r['modes'][mode]['route']] for r in subset]).sum(0).tolist() for mode in ['reference','adaptive','joint']})
        fixed={name:dict(counts=np.array([obs[r['id']]['quality'][k] for r in rows]).sum(0).tolist(),avg3_percent=float(100*np.mean([obs[r['id']]['quality'][k] for r in rows]))) for k,name in enumerate(['joint','text','refined','fusion'])};best=max(fixed,key=lambda k:fixed[k]['avg3_percent'])
        output[f]=dict(n=len(rows),complete=len(rows)==expected,all_parity_checks_pass=True,quality=quality,fixed_quality_controls=fixed,best_fixed_avg3=best,adaptive_matches_best_fixed_avg3=quality['adaptive']['avg3_percent']>=fixed[best]['avg3_percent']-1e-8,mean_timing=timing,strata=strata,expansions=sum(r['modes']['adaptive']['refinement_executed'] for r in rows),routes=dict(Counter(r['modes']['adaptive']['route'] for r in rows)),source_components=len(set(source)),hosts=len(set(host)),warm_two_resident_replicas=True,all_verification_and_snapshot_work_included=True,graphs_enabled=False)
    result=dict(models=output,previously_inspected_development_only=True,fresh_confirmation=False,no_main_benchmark_table_change=True,cost='Mean actual wall time and sum of CUDA stage intervals, not provisioned GPU-hours, energy or serving throughput.',scope='J uses visual pages plus scoped supporting chunks. Text retrieval scoped to retrieved documents. Human chart training curriculum has one known chart. This is not the full VisDoM benchmark.',confidence='Paired 5000-replicate actual-source-connected-component and host clustered bootstrap; small cluster counts limit reliability. No outliers removed.',incomplete=any(not r['complete'] for r in output.values()) or len(output)!=3)
    atomic(HERE/('RESULTS_'+tag+'.json'),result)
    lines=['# Actual adaptive-serving development pilot','', 'The same frozen B313 method is used for every checkpoint: observe J/T, source-rank them, and execute planning only below a calibrated adequacy threshold. Source-verification weights are fitted on training data; old CHECK64 is repeatedly inspected development, not fresh confirmation.','', '| Model | n | Adaptive strict / factual / complete | Adaptive Avg3 | Best fixed Avg3 | Response time saved vs always planning | CUDA stage time saved vs always planning |','|---|---:|---|---:|---:|---:|---:|']
    for f,r in output.items():
        t=r['mean_timing']['adaptive_vs_reference'];s=lambda k:t[k]['actual_source_component_bootstrap']['saving_percent'];lines.append('| '+f+' | '+str(r['n'])+' | '+' / '.join(map(str,r['quality']['adaptive']['counts']))+' | %.2f%% | %.2f%% | %.2f%% | %.2f%% |'%(r['quality']['adaptive']['avg3_percent'],r['fixed_quality_controls'][r['best_fixed_avg3']]['avg3_percent'],s('wall_seconds'),s('gpu_seconds')))
    lines += ['', 'Counts are out of n, in strict/factual/complete order. Avg3 is their equal mean. Incomplete panels can be biased by completion time and are not final results. Exact confidence intervals, source-stratum outcomes and standalone-J costs are in the JSON.','', 'All executed QA answers, routes and source scores pass parity checks. Cost includes actual cache snapshots, suffix queries and both readouts. Two resident replicas, warmed and counterbalanced; no graph replay, model loading, energy or throughput claim. Summed CUDA intervals are not provisioned GPU-hours.','', 'J sees images plus scoped supporting chunks. Native pages use top-five retrieval from the target paper plus nine hashed distractor papers; BM25 is scoped to visually retrieved document IDs. Chart questions use one known original human-TRAIN chart. The fusion quality control uses those same inputs, not historical global textual retrieval. This is neither the full VisDoM benchmark nor a fresh quality confirmation.','']
    (HERE/('REPORT_'+tag+'.md')).write_text('\n'.join(lines))
    print(json.dumps({f:dict(n=r['n'],quality=r['quality'],timing=r['mean_timing'],strata=r['strata']) for f,r in output.items()}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='native');p.add_argument('--require-complete',action='store_true');a=p.parse_args();main(a.tag,a.require_complete)
