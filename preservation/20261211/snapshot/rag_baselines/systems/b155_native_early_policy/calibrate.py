"""Calibration-only high-precision early threshold selection, never test labels."""
import hashlib,json
from pathlib import Path
import numpy as np
from systems.b155_native_early_policy.reserve import HERE
from systems.b155_native_early_policy.native import atomic,read

def main():
    result={}
    for family in ['q3','q35','gemma4_e4b']:
        rows=read(HERE/'data'/(family+'_calibration.jsonl'));assert len(rows)==128
        alternatives=[]
        for kind,folder in [('base','calibration_base'),('trained','calibration')]:
            values=[json.loads((HERE/folder/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text()) for r in rows]
            scores=np.array([v['policy'].get('logit_margin',0.) for v in values]);targets=np.array([r['target']=='A' for r in rows]);eligible=np.array([bool(r['draft'].strip()) for r in rows])
            assert np.isfinite(scores).all(), 'Nonfinite policy margin; do not select a threshold'
            choices=[]
            for threshold in sorted(set(scores[eligible].tolist()),reverse=True):
                accept=eligible & (scores>=threshold)
                # This is an empirical precision constraint on calibration,
                # not a finite-sample population guarantee.
                if bool((accept & ~targets).any()):continue
                choices.append(dict(margin=float(threshold),exits=int(accept.sum()),
                    unsafe_source_or_answer_exits=0,accepted_ids=[r['question_id'] for r,a in zip(rows,accept) if a]))
            choice=max(choices,key=lambda v:(v['exits'],v['margin'])) if choices else dict(margin=1e30,exits=0,unsafe_source_or_answer_exits=0,accepted_ids=[])
            alternatives.append(dict(choice,kind=kind,adapter_path=str(HERE/'checkpoints'/family/'adapter') if kind=='trained' else None,
                mean_classifier_gpu_seconds=float(np.mean([v['policy']['gpu_seconds'] for v in values])),
                calibration_source_sha256=hashlib.sha256((HERE/'data'/(family+'_calibration.jsonl')).read_bytes()).hexdigest()))
        # Coverage breaks ties by cheaper measured forward, then no-adapter.
        selected=max(alternatives,key=lambda v:(v['exits'],-v['mean_classifier_gpu_seconds'],v['kind']=='base'))
        head=dict(selected,family=family,enabled=selected['exits']>0,profile='full' if family=='q35' else 'fusion',
            prefix='direct' if family=='q35' else 'visual',
            rule='Maximize coverage subject to zero observed incorrect, incomplete, nonfactual or unsupported KEEP on native calibration; tie: cheaper classifier forward',
            point_estimate_only=True,confirmation_data_used=False)
        atomic(HERE/'calibrated'/family/'selected.json',head)
        result[family]=dict(selected=head,alternatives=alternatives)
    atomic(HERE/'calibrated/SELECTION.json',dict(models=result,
        measured_parallel_serving_and_full_reference_grading_still_required=True,
        success_demonstrated=False,old_failed_confirmation_used=False))

if __name__=='__main__':main()
