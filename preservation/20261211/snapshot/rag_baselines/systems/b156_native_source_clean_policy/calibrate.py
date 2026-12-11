"""Native calibration of source-supported checks on existing answer roots."""
import hashlib,json
import numpy as np
from systems.b156_native_source_clean_policy.reserve import HERE
from systems.b156_native_source_clean_policy.native import atomic,read

def main():
    result={}
    for family in ['q3','q35','gemma4_e4b']:
        path=HERE/'data'/(family+'_calibration.jsonl');rows=read(path)
        roots=['direct'] if family=='q35' else ['visual','text']
        assert len(rows)==128*len(roots) and len({r['question_id'] for r in rows})==128
        alternatives=[]
        for kind,folder in [('base','calibration_base'),('trained','calibration')]:
            values={r['id']:json.loads((HERE/folder/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text()) for r in rows}
            nodes={};accepted_union=set();return_times={}
            for root in roots:
                local=[r for r in rows if r['prefix']==root];assert len(local)==128
                scores=np.array([values[r['id']]['policy'].get('logit_margin',0.) for r in local])
                targets=np.array([r['target']=='A' for r in local]);eligible=np.array([bool(r['draft'].strip()) for r in local])
                assert np.isfinite(scores).all()
                choices=[]
                for threshold in sorted(set(scores[eligible].tolist()),reverse=True):
                    accept=eligible & (scores>=threshold)
                    if bool((accept & ~targets).any()):continue
                    choices.append(dict(margin=float(threshold),exits=int(accept.sum()),accepted_ids=[r['question_id'] for r,a in zip(local,accept) if a]))
                node=max(choices,key=lambda v:(v['exits'],v['margin'])) if choices else dict(margin=1e30,exits=0,accepted_ids=[])
                if node['exits'] and bool((eligible & ~targets).any()):
                    # Use the empty score interval, rather than placing the
                    # threshold exactly on a BF16-derived calibration score.
                    lower=float(scores[eligible & ~targets].max())
                    upper=float(scores[eligible & (scores>=node['margin'])].min())
                    threshold=(lower+upper)/2
                    assert lower<threshold<upper
                    assert set(r['question_id'] for r,a in zip(local,eligible & (scores>=threshold)) if a)==set(node['accepted_ids'])
                    node['margin']=threshold;node['calibration_separation_interval']=[lower,upper]
                node.update(enabled=node['exits']>0,unsafe_source_or_answer_exits=0)
                nodes[root]=node;accepted_union.update(node['accepted_ids'])
                for r in local:
                    if r['question_id'] in node['accepted_ids']:
                        return_times[r['question_id']]=min(return_times.get(r['question_id'],float('inf')),r['prefix_wall_seconds'])
            alternatives.append(dict(kind=kind,nodes=nodes,exits=len(accepted_union),accepted_ids=sorted(accepted_union),
                mean_accepted_prefix_wall_seconds=float(np.mean(list(return_times.values()))) if return_times else 1e30,
                adapter_path=str(HERE/'checkpoints'/family/'adapter') if kind=='trained' else None,
                mean_classifier_gpu_seconds=float(np.mean([v['policy']['gpu_seconds'] for v in values.values()])),
                calibration_source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        selected=max(alternatives,key=lambda v:(v['exits'],-v['mean_accepted_prefix_wall_seconds'],-v['mean_classifier_gpu_seconds'],v['kind']=='base'))
        head=dict(selected,family=family,enabled=selected['exits']>0,profile='full' if family=='q35' else 'fusion',
            prefix='direct' if family=='q35' else 'visual',
            rule='Maximize the union of source-supported correct exits under zero observed unsafe KEEP at each existing answer root. Ties: earlier accepted root, cheaper forward, then no adapter.',
            point_estimate_only=True,confirmation_data_used=False,max_policy_forwards=len(roots),
            solver_and_reader_weights_unchanged=True)
        atomic(HERE/'calibrated'/family/'selected.json',head);result[family]=dict(selected=head,alternatives=alternatives)
    atomic(HERE/'calibrated/SELECTION.json',dict(models=result,measured_parallel_serving_and_full_reference_grading_still_required=True,success_demonstrated=False,old_failed_confirmation_used=False))

if __name__=='__main__':main()
