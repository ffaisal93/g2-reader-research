"""Fresh-confirmation replay evaluation; never updates the frozen controller."""
import hashlib,json,time
import joblib
import numpy as np
from systems.b138_state_aware_cascade.runner import EXP,atomic
from systems.b138_state_aware_cascade.learn import features,predict,select,ARMS,KEYS,FIXED_COST,CASCADE_COST
from systems.b138_state_aware_cascade.canonical import key

def paired_interval(a,b,groups):
    rng=np.random.default_rng(138);diff=a-b;unique=sorted(set(groups))
    sums=np.array([sum(diff[i] for i,g in enumerate(groups) if g==u) for u in unique]);counts=np.array([sum(g==u for g in groups) for u in unique])
    draws=rng.integers(0,len(unique),(10000,len(unique)));samples=sums[draws].sum(1)/counts[draws].sum(1)
    return (100*np.quantile(samples,[.025,.975])).tolist()

def main():
    freeze=json.loads((EXP/'frozen/READY.json').read_text())
    assert hashlib.sha256((EXP/'data/questions.jsonl').read_bytes()).hexdigest()==freeze['source_question_hash'],'Question split changed after freezing'
    rows=[json.loads(l) for l in (EXP/'data/questions.jsonl').open()];rows=[r for r in rows if r['cascade_split']=='confirmation']
    output={};lines=['# State-aware cascade: fresh confirmation','',f'{len(rows)} source-disjoint questions per model. Policies were frozen before these judgments were read.','', 'Replay call counts below are **not measured inference latency**. The reference-conditioned 27B judge is used offline only.','', '| Model | Method | Strict | Factual | Complete | Mean | Logical calls |','|---|---|---:|---:|---:|---:|---:|']
    for family in ['q3','q35','gemma4_e4b']:
        head=joblib.load(EXP/'frozen'/family/'head.joblib');x=features(family,rows)
        start=time.perf_counter();predicted=predict(head['model'],x,head['kind']);route=select(predicted,head['stop_margin'],head['repair_margin']);seconds=time.perf_counter()-start
        all_scores={}
        for arm in ARMS:
            scores=[]
            for r in rows:
                pred=EXP/'evaluation'/family/arm/'records'/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')
                text=json.loads(pred.read_text())['answer'];p=EXP/'canonical/judgments'/('anonymous__'+key(r['id'],text)+'.json')
                v=json.loads(p.read_text())['judge'];assert all(type(v[k]) is bool for k in KEYS)
                exists=bool(text.strip());scores.append([float(v[k]) if exists else 0. for k in KEYS])
            all_scores[arm]=np.asarray(scores)
        routed=np.array([all_scores[head['arms'][j]][i] for i,j in enumerate(route)])
        routed_records=[]
        for i,r in enumerate(rows):
            arm=head['arms'][route[i]];source=EXP/'evaluation'/family/arm/'records'/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json');v=json.loads(source.read_text())
            v.update({'arm':'learned_cascade','selected_arm':arm,'prediction_provenance':'frozen-head replay over cached counterfactuals; actual conditional execution is separately benchmarked','predicted_strict_gain_direct_and_repair':predicted[i].tolist(),'canonical_grade_key':key(r['id'],v['answer']),'observed_scores':routed[i].tolist()})
            atomic(EXP/'evaluation'/family/'learned_cascade/records'/source.name,v);routed_records.append(v)
        (EXP/'evaluation'/family/'ROUTED_PREDICTIONS.jsonl').write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in routed_records))
        cost=np.array([1.,2.,CASCADE_COST[head['arms'][2]]]);calls=cost[route].mean()
        # Standard VisDoM fusion is three calls; cascade fusion costs four after its draft.
        fallback=head['arms'][2];cap_route=[]
        for r in rows:
            v=json.loads((EXP/'evaluation'/family/'direct/records'/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text())
            cap_route.append(bool(not v['answer'].strip() or v['generation']['output_tokens']>=v['generation']['max_tokens']))
        cap_route=np.asarray(cap_route);cap_scores=np.where(cap_route[:,None],all_scores[fallback],all_scores['direct'])
        cap_calls=float(np.where(cap_route,CASCADE_COST[fallback],1.).mean())
        controls={**all_scores,'truncation_gate_replay':cap_scores,'learned_cascade':routed};fixed_cost={**FIXED_COST,'truncation_gate_replay':cap_calls,'learned_cascade':float(calls)}
        summaries={}
        for arm,scores in controls.items():
            mean=scores.mean(0)*100;summaries[arm]={'strict':mean[0],'factual':mean[1],'complete':mean[2],'average':float(mean.mean()),'logical_calls':fixed_cost[arm]}
            lines.append('| {} | {} | {:.2f}% | {:.2f}% | {:.2f}% | {:.2f}% | {:.2f} |'.format(family,arm,*mean,mean.mean(),fixed_cost[arm]))
        fallback=head['arms'][2];reference=all_scores[fallback];delta=(routed-reference).mean(0)*100
        quality=bool(delta[0]>=-1 and delta.mean()>=-1);saving=bool(calls<fixed_cost[fallback])
        times=[json.loads(p.read_text()) for p in (EXP/'timing'/family).glob('*.json')]
        actual_scores={};mismatches={mode:0 for mode in ['always_full','cascade']};lookup={r['id']:i for i,r in enumerate(rows)}
        for mode in ['always_full','cascade']:
            values=[]
            for v in times:
                i=lookup[v['id']];arm=head['arms'][route[i]] if mode=='cascade' else fallback
                cached=json.loads((EXP/'evaluation'/family/arm/'records'/(hashlib.sha256(v['id'].encode()).hexdigest()+'.json')).read_text())['answer'].strip()
                text=v[mode]['answer'].strip();mismatches[mode]+=int(cached!=text)
                grade=json.loads((EXP/'canonical/judgments'/('anonymous__'+key(v['id'],text)+'.json')).read_text())['judge'];values.append([float(grade[k]) if text else 0. for k in KEYS])
            if values:actual_scores[mode]=(np.array(values).mean(0)*100).tolist()
        timing={}
        for measure in ['wall_seconds','generation_gpu_seconds','gpu_seconds_including_feature_capture','estimated_parallel_critical_path_seconds','calls','input_tokens','output_tokens']:
            if times:
                old=np.array([v['always_full'][measure] for v in times]);new=np.array([v['cascade'][measure] for v in times])
                timing[measure]={'always_full_mean':float(old.mean()),'cascade_mean':float(new.mean()),'relative_reduction_percent':float(100*(old.sum()-new.sum())/max(old.sum(),1e-9))}
        strongest_strict=max(all_scores[a][:,0].mean() for a in ARMS[2:])*100
        strongest_average=max(all_scores[a].mean() for a in ARMS[2:])*100
        groups=[r['source_group_id'] for r in rows]
        output[family]={'methods':summaries,'selected_fallback':fallback,'routes':{arm:int(sum(route==i)) for i,arm in enumerate(head['arms'])},'delta_vs_selected_fallback_pp':delta.tolist(),'strict_delta_95CI_pp':paired_interval(routed[:,0],reference[:,0],groups),'average_delta_95CI_pp':paired_interval(routed.mean(1),reference.mean(1),groups),'bootstrap_source_groups':len(set(groups)),'quality_point_estimate_within_1pp':quality,'within_1pp_of_strongest_fixed_strict_and_average':bool(routed[:,0].mean()*100>=strongest_strict-1 and routed.mean()*100>=strongest_average-1),'fewer_logical_calls_than_standard_fallback':saving,'inference_savings_proven':False,'controller_batch_seconds':seconds,'controller_questions':len(rows),'selection_frozen':True,'matched_online_timing':{'questions':len(times),'measurements':timing,'actual_execution_quality_strict_factual_complete':actual_scores,'exact_answer_mismatches_vs_replay':mismatches,'caveat':'single-request HF execution, eight workers; sequential wall time is not optimized parallel-serving latency. Critical path is estimated from stage timings, not an actual parallel measurement.'}}
    atomic(EXP/'RESULTS.json',{'confirmation_n':len(rows),'models':output,'policy_frozen_before_confirmation':True,'timing':'replay only; matched online timing required before cost claim'})
    lines.extend(['','## Matched online timing','','Sixteen questions per model, fixed by ID hash before inspecting confirmation outcomes. Eight independent GPU workers; actual conditional skips, model/head loading excluded equally. Standard VisDoM costs three calls, including no unnecessary initial draft. Wall times below are sequential execution. Feature-inclusive GPU time is measured; ideal parallel critical paths are estimated from stage timings and do not measure real parallel serving.','','| Model | Always-full sequential seconds | Cascade sequential seconds | Sequential reduction | GPU-time reduction incl. features | Estimated parallel-path reduction |','|---|---:|---:|---:|---:|---:|'])
    for family,v in output.items():
        t=v['matched_online_timing']['measurements']
        if t:lines.append('| {} | {:.2f} | {:.2f} | {:.2f}% | {:.2f}% | {:.2f}% |'.format(family,t['wall_seconds']['always_full_mean'],t['wall_seconds']['cascade_mean'],t['wall_seconds']['relative_reduction_percent'],t['gpu_seconds_including_feature_capture']['relative_reduction_percent'],t['estimated_parallel_critical_path_seconds']['relative_reduction_percent']))
    lines.extend(['','No success claim follows from call counts alone. Examine quality intervals and the strongest fixed controls. Timing describes the HF single-request runtime, not vLLM production serving.'])
    (EXP/'RESULTS.md').write_text('\n'.join(lines)+'\n');print(json.dumps(output,indent=2))
if __name__=='__main__':main()
