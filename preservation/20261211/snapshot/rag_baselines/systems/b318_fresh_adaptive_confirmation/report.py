"""Report the frozen prospective cohort without selecting a new policy."""
import json,hashlib
from collections import Counter
import numpy as np
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
from systems.b318_fresh_adaptive_confirmation.reserve import HERE
from systems.b317_shared_adaptive_serving.report import intervals,source_components
ARMS=['joint','text','refined','fusion','adaptive'];METRICS=['correct','factually_correct','complete']
def main():
    meta={r['id']:r for r in read(HERE/'INPUTS.jsonl')};mapping=json.loads((HERE/'teacher/PRIMARY_MAP.json').read_text());out={};ids=sorted(meta)
    from systems.b294_matched_fusion_control.grade import judge_module
    system=judge_module().SYSTEM;requests={r['uid']:r for r in read(HERE/'teacher/primary_inputs.jsonl')}
    for f in ['q3','q35','gemma4_e4b']:
        rows=[];y=[]
        for q in ids:
            p=HERE/'records'/f/(hashlib.sha256(q.encode()).hexdigest()+'.json');r=json.loads(p.read_text());assert r['complete'] and all(r['checks'].values());assert r['input_sha256']==hashlib.sha256(json.dumps(meta[q],sort_keys=True).encode()).hexdigest();values=[]
            for arm in ARMS:
                uid=mapping[f+'::'+arm+'::'+q];request=requests[uid];assert request['draft']==r['answers'][arm];label=json.loads((HERE/'teacher/primary'/(uid+'.json')).read_text());v=label['judge'];assert all(isinstance(v[k],bool) for k in METRICS),'Malformed label is never a negative'
                if request['draft'].strip():
                    prompt='Candidate type: final_answer\nQuestion: '+request['question']+'\nReference answer: '+request['reference']+'\nCandidate:\n'+request['draft'];assert label['prompt_sha256']==hashlib.sha256((system+prompt).encode()).hexdigest();assert label['finish_reason']=='stop','Unfinished label must be repaired, not scored false'
                else:assert label['deterministic_empty']
                values.append([int(v[k]) for k in METRICS])
            assert r['adaptive']['host']==r['reference']['host'] and r['adaptive']['job']==r['reference']['job'],'An allocation-interrupted pair needs a paired timing rerun'
            rows.append(dict(r,modes={k:r[k] for k in ['reference','adaptive']}));y.append(values)
        assert len(rows)==48;y=np.array(y);quality={arm:dict(counts=y[:,i].sum(0).tolist(),avg3_percent=float(100*y[:,i].mean())) for i,arm in enumerate(ARMS)};source=source_components(rows,meta);hosts=[r['adaptive']['host'] for r in rows];groups=np.array(['chart' if meta[q]['curriculum']=='human_chart_train' else meta[q]['stratum'] for q in ids]);strata={}
        for g in ['prose','figure_or_table','chart']:
            mask=groups==g;assert mask.sum()==16;strata[g]={arm:y[mask,i].sum(0).tolist() for i,arm in enumerate(ARMS)}
        timing={metric:dict(actual_source_component_bootstrap=intervals(rows,metric,'reference',source),host_bootstrap=intervals(rows,metric,'reference',hosts),adaptive_mean=float(np.mean([r['adaptive'][metric] for r in rows])),reference_mean=float(np.mean([r['reference'][metric] for r in rows]))) for metric in ['wall_seconds','gpu_seconds']};best=max(ARMS[:4],key=lambda arm:quality[arm]['avg3_percent']);delta=quality['adaptive']['avg3_percent']-quality[best]['avg3_percent'];out[f]=dict(n=48,quality=quality,best_fixed_by_avg3=best,adaptive_avg3_delta_pp=delta,adaptive_matches_best_fixed_avg3=delta>=-1e-8,strata=strata,actual_timing=timing,expansions=sum(r['adaptive']['refinement_executed'] for r in rows),routes=dict(Counter(r['adaptive']['route'] for r in rows)),source_components=len(set(source)),hosts=len(set(hosts)),allocation_interrupted_acquisition_attempts=sum(len(r.get('allocation_interrupted_attempts',[])) for r in rows))
    result=dict(models=out,independent_frozen_policy_confirmation=True,policy_never_selected_or_adjusted_using_these_outcomes=True,sample_size=48,source_design='16 native prose papers,16 native figure/table papers,16 original human TRAIN charts. Same actual top5/scoped BM25 protocol. Human charts are known region, not retrieval.',not_full_visdom_benchmark=True,observed_common_quality_and_mean_cost_win=all(v['adaptive_matches_best_fixed_avg3'] and all(v['actual_timing'][m]['actual_source_component_bootstrap']['saving_percent']>0 for m in ['wall_seconds','gpu_seconds']) for v in out.values()),population_noninferiority_not_established=True,small_cohort_and_source_cluster_limitations=True,no_final_benchmark_table_change=True)
    atomic(HERE/'RESULTS.json',result);lines=['# Frozen independent-source adaptive confirmation','', 'Policy and weights were frozen before selecting this panel. No confirmation label enters fitting, thresholds, or policy selection. This small native/known-chart cohort is separate from the full VisDoM benchmark.','', '| Model | Strongest fixed control | Fixed Avg3 | Adaptive Avg3 | Strict / factual / complete | Latency saved vs always planning | CUDA time saved vs always planning |','|---|---|---:|---:|---|---:|---:|']
    for f,r in out.items():lines.append('| '+f+' | '+r['best_fixed_by_avg3']+' | %.2f%% | %.2f%% | '%(r['quality'][r['best_fixed_by_avg3']]['avg3_percent'],r['quality']['adaptive']['avg3_percent'])+' / '.join(map(str,r['quality']['adaptive']['counts']))+' | %.2f%% | %.2f%% |'%(r['actual_timing']['wall_seconds']['actual_source_component_bootstrap']['saving_percent'],r['actual_timing']['gpu_seconds']['actual_source_component_bootstrap']['saving_percent']))
    lines+=['','Counts out of48. Avg3 is the equal mean of strict correctness, factuality and completeness. Best fixed is an offline reported control, never an online oracle. Joint/text/refined/fusion controls all receive identical supplied sources. Quality is judged offline by the unchanged anonymous27B primary rubric, not certified human truth.','', 'Actual cost compares counterbalanced, fully executed adaptive and always-planning reference requests on two warm resident replicas. It includes all verification/cache work. Model loading, acquisition retries, energy, provisioned GPU-hours and throughput are separate from this service-latency measurement. Interrupted paired acquisitions are retained in records.','', 'Stratum outcomes, confidence intervals, routes and every fixed actor are in RESULTS.json. An observed small-panel win does not prove population non-inferiority or success on every model family. No thresholds may be retuned on these outcomes.','']
    (HERE/'REPORT.md').write_text('\n'.join(lines));print(json.dumps(result))
if __name__=='__main__':main()
