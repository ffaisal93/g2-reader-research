"""Component comparison only: safe native-calibration coverage and probe cost."""
import hashlib,json
import numpy as np
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b156_native_source_clean_policy.reserve import HERE as PARENT
from systems.b157_shared_source_encoder.model import HERE,DATA

def summarize(rows,folder):
    paths={r['id']:folder/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json') for r in rows}
    if not all(p.exists() for p in paths.values()):return dict(ready=False)
    values={k:json.loads(p.read_text()) for k,p in paths.items()};nodes={};accepted=set();times={}
    for root in sorted({r['prefix'] for r in rows}):
        local=[r for r in rows if r['prefix']==root]
        score=np.array([values[r['id']]['policy'].get('logit_margin',-1e30) for r in local])
        eligible=np.array([bool(r['draft'].strip()) and values[r['id']].get('eligible',True) for r in local]);target=np.array([r['target']=='A' for r in local])
        assert np.isfinite(score).all()
        unsafe=score[eligible & ~target];lower=float(unsafe.max()) if len(unsafe) else -float('inf')
        keep=eligible & (score>lower)
        assert not bool((keep & ~target).any())
        upper=float(score[keep].min()) if bool(keep.any()) else 1e30
        threshold=(lower+upper)/2 if len(unsafe) and bool(keep.any()) else upper
        ids=[r['question_id'] for r,v in zip(local,keep) if v]
        nodes[root]=dict(enabled=bool(ids),margin=threshold,exits=len(ids),accepted_ids=ids,unsafe_observed_calibration_exits=0)
        accepted.update(ids)
        for r in local:
            if r['question_id'] in ids:times[r['question_id']]=min(times.get(r['question_id'],1e30),r['prefix_wall_seconds'])
    return dict(ready=True,native_calibration_questions=len({r['question_id'] for r in rows}),nodes=nodes,safe_exit_questions=len(accepted),accepted_ids=sorted(accepted),
        mean_earliest_accepted_prefix_seconds=float(np.mean(list(times.values()))) if times else None,
        mean_probe_gpu_seconds_per_state=float(np.mean([v['policy']['gpu_seconds'] for v in values.values()])),
        probe_gpu_seconds_per_question_if_every_root_checked=float(sum(v['policy']['gpu_seconds'] for v in values.values())/len({r['question_id'] for r in rows})),
        forward_executed_states=sum(v['policy'].get('forward_executed',not v['policy'].get('skipped_empty_draft',False)) for v in values.values()),
        empirical_calibration_only=True,full_pipeline_quality_or_cost_demonstrated=False)

def main():
    output={};all_dominates=True;all_ready=True
    for family in ['q3','q35','gemma4_e4b']:
        rows=read(DATA/(family+'_calibration.jsonl'))
        methods={name:summarize(rows,folder/family) for name,folder in [('shared_encoder',HERE/'calibration'),('untrained_2b',PARENT/'calibration_base'),('trained_2b',PARENT/'calibration')]}
        ready=all(m['ready'] for m in methods.values());all_ready &= ready
        if ready:
            best=max([methods['untrained_2b'],methods['trained_2b']],key=lambda m:(m['safe_exit_questions'],-m['mean_probe_gpu_seconds_per_state']))
            encoder=methods['shared_encoder'];dominates=encoder['safe_exit_questions']>0 and encoder['safe_exit_questions']>=best['safe_exit_questions'] and encoder['mean_probe_gpu_seconds_per_state']<=best['mean_probe_gpu_seconds_per_state']
        else:dominates=False
        all_dominates &= dominates;output[family]=dict(methods=methods,shared_encoder_component_dominates_best_2b=dominates)
    result=dict(models=output,all_candidates_ready=all_ready,shared_encoder_component_dominates_all_three=bool(all_ready and all_dominates),
        one_shared_parameter_set=True,same_native_FIT_pool=True,confirmation_records_used=False,success_demonstrated=False,
        limitation='Coverage thresholds are fitted on calibration. This is a component screen, not held-out accuracy, actual cancellation savings, or proof of generalization.')
    atomic(HERE/'COMPONENT_COMPARISON.json',result);print(json.dumps(result,indent=2),flush=True);return result

if __name__=='__main__':main()
