"""Development-only zero-relative-harm ablation; not an inference-cost result."""
import hashlib,itertools,json
from pathlib import Path
import numpy as np
from systems.b158_native_continuation_value.collect import HERE,SOURCE,ROOT
from systems.b156_native_source_clean_policy.native import read,atomic

KEYS=['correct','factually_correct','complete']

def unstarted_gpu_forecast(reference,root):
    """Ignore all in-flight work; credit only stages not yet dispatched.

    In the full graph actor0 owns the direct draft. Actor1 can advance
    search->locate->ground->text while that draft is running. The checking
    parent blocks dispatch while evaluating a completed answer. Completion
    order therefore identifies the strictly future dependency stages.
    Timing variation still makes this a forecast, not measured savings.
    """
    trace=reference['trace'];future={'solve'}
    if reference.get('profile')=='full' and root=='direct':
        positions={v['stage']:i for i,v in enumerate(trace)};boundary=positions['prefix']
        for parent,child in [('search','locate'),('locate','ground'),('ground','text')]:
            if positions[parent]>boundary:future.add(child)
    return sum(v['generation_gpu_seconds']+v.get('feature_gpu_seconds',0.) for v in trace if v['stage'] in future)

def screen(rows,values,references,full_scores):
    nodes={};detail={}
    for root in sorted({r['prefix'] for r in rows}):
        local=[r for r in rows if r['prefix']==root];scores=np.array([values[r['id']]['policy'].get('logit_margin',-1e30) for r in local])
        eligible=np.array([bool(r['draft'].strip()) and values[r['id']].get('eligible',True) for r in local])
        safe=np.array([all(a>=b for a,b in zip(r['primary_score'],full_scores[r['question_id']])) for r in local])
        lower=float(scores[eligible & ~safe].max()) if bool((eligible & ~safe).any()) else -float('inf')
        keep=eligible & (scores>lower);upper=float(scores[keep].min()) if bool(keep.any()) else 1e30
        threshold=(lower+upper)/2 if np.isfinite(lower) and bool(keep.any()) else upper
        assert not bool((keep & ~safe).any())
        nodes[root]=dict(enabled=bool(keep.any()),margin=threshold,accepted_ids=[r['question_id'] for r,v in zip(local,keep) if v],
            relative_harms_observed=0,source_support_required_as_hard_veto=False)
        prefix_quality=np.asarray([r['primary_score'] for r in local],dtype=int)
        continued_quality=np.asarray([full_scores[r['question_id']] for r in local],dtype=int)
        detail[root]=dict(nonempty=int(eligible.sum()),primary_correct=sum(all(r['primary_score']) for r in local),
            relative_nonharmful=int((eligible & safe).sum()),calibrated_relative_nonharmful_exits=int(keep.sum()),
            metric_order=KEYS,continuation_repairs=((continued_quality>prefix_quality)&eligible[:,None]).sum(axis=0).astype(int).tolist(),
            continuation_harms=((continued_quality<prefix_quality)&eligible[:,None]).sum(axis=0).astype(int).tolist(),
            continuation_no_metric_change=((continued_quality==prefix_quality).all(axis=1)&eligible).sum().item())
    alternatives=[];by_question={}
    for r in rows:by_question.setdefault(r['question_id'],{})[r['prefix']]=r
    roots=list(nodes)
    for enabled in itertools.product([False,True],repeat=len(roots)):
        allowed={root for root,v in zip(roots,enabled) if v and nodes[root]['enabled']};accepted={};deltas=np.zeros(3);checks=0.;probe_gpu=0.;saved_solver=0.;saved_unstarted=0.
        for qid,local in by_question.items():
            ref=references[qid]['reference'];order=sorted(local,key=lambda root:(ref['root_answer_ready_seconds'][root],root!='visual'))
            for root in order:
                r=local[root];v=values[r['id']];probe=v['policy']
                if root not in allowed or not r['draft'].strip() or not v.get('eligible',True):continue
                checks+=1;probe_gpu+=probe['gpu_seconds']
                if probe.get('logit_margin',-1e30)>=nodes[root]['margin']:
                    accepted[qid]=root;deltas+=np.asarray(r['primary_score'])-np.asarray(full_scores[qid])
                    saved_solver+=sum(v['generation_gpu_seconds']+v.get('feature_gpu_seconds',0.) for v in ref['trace'] if v['stage']=='solve')
                    saved_unstarted+=unstarted_gpu_forecast(ref,root);break
        assert bool((deltas>=0).all())
        alternatives.append(dict(enabled_roots=sorted(allowed),exits=len(accepted),accepted=accepted,
            quality_delta_counts=deltas.astype(int).tolist(),classification_forwards=int(checks),classification_gpu_seconds=probe_gpu,
            estimated_saved_final_solver_gpu_seconds=saved_solver,conservative_solver_only_net_gpu_seconds=saved_solver-probe_gpu,
            estimated_unstarted_continuation_gpu_seconds=saved_unstarted,unstarted_work_net_gpu_forecast=saved_unstarted-probe_gpu))
    best=max(alternatives,key=lambda v:(v['unstarted_work_net_gpu_forecast'],v['exits'],-v['classification_forwards']))
    return dict(nodes=nodes,root_diagnostics=detail,best=best,alternatives=alternatives,
        scope='Same native calibration scores; source-veto versus continuation-value threshold target. No retraining on these questions and no fresh test used.',
        cost_is_forecast_only=True,does_not_establish_cancellation_savings_or_latency=True)

def main():
    mapping=json.loads((HERE/'teacher/MAP.json').read_text());models={}
    for family in ['q3','q35','gemma4_e4b']:
        records={r['id']:r for r in [json.loads(p.read_text()) for p in (HERE/'reference'/family).glob('*.json')]};assert len(records)==128
        full_scores={qid:[int(json.loads((HERE/'teacher/primary'/(mapping[family+'::'+qid]+'.json')).read_text())['judge'][k]) for k in KEYS] for qid in records}
        rows=read(SOURCE/'data'/(family+'_calibration.jsonl'));methods={}
        for name,folder in [('base',SOURCE/'calibration_base'),('trained',SOURCE/'calibration'),('shared_encoder',ROOT/'experiments/b157_shared_source_encoder/calibration')]:
            values={r['id']:json.loads((folder/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text()) for r in rows}
            methods[name]=screen(rows,values,records,full_scores)
        selected=max(methods,key=lambda name:(methods[name]['best']['unstarted_work_net_gpu_forecast'],methods[name]['best']['exits'],name=='base'))
        models[family]=dict(methods=methods,selected=selected,reference_quality_counts=np.sum(list(full_scores.values()),axis=0).astype(int).tolist())
    value=dict(models=models,calibration_questions=128,fresh_test_used=False,weights_updated_on_calibration=False,
        no_observed_relative_harm_not_a_population_guarantee=True,source_veto_not_silently_redefined_in_old_results=True,
        empirical_measured_quality_cost_success_demonstrated=False,
        next_required='Actual matched adaptive/reference execution, cheap controls and independent grading before any untouched confirmation.')
    atomic(HERE/'CONTINUATION_OPPORTUNITY.json',value);return value

if __name__=='__main__':main()
