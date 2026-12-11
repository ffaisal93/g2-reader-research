"""Compare copied answers using existing canonical grades, no regrading."""
import hashlib,json
import numpy as np
from systems.b278_pointwise_source_choice.run import HERE,DATA,FAMILIES
from systems.b156_native_source_clean_policy.native import read,atomic

def report():
    rows=read(DATA/'INPUTS.jsonl');mapping=json.loads((DATA/'teacher/MAP.json').read_text());result={}
    for family in FAMILIES:
        records=[json.loads((HERE/'records'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text()) for r in rows]
        assert all(r['source_prefill_replay_exact_AB_logits'] for r in records)
        arrays={arm:np.asarray([[int(json.loads((DATA/'teacher/primary'/(mapping[family+'::'+arm+'::'+r['id']]+'.json')).read_text())['judge'][k]) for k in ['correct','factually_correct','complete']] for r in rows]) for arm in ['joint_neutral','text_neutral','joint_visual_priority']}
        take=np.asarray([r['choose_text'] for r in records]);j=arrays['joint_neutral'];t=arrays['text_neutral'];policy=np.where(take[:,None],t,j);values=dict(arrays,pointwise_choice=policy)
        result[family]=dict(percent={a:(100*v.mean(0)).tolist() for a,v in values.items()},avg3_percent={a:float(100*v.mean()) for a,v in values.items()},text_choices=int(take.sum()),repairs_vs_joint=((policy-j)>0).sum(0).tolist(),harms_vs_joint=((policy-j)<0).sum(0).tolist(),mean_query_gpu_seconds=float(np.mean([r['scores']['joint']['query_gpu_seconds']+(r['scores']['text']['query_gpu_seconds'] if not r['equal_candidate_skipped'] else 0) for r in records])),equal_candidates=sum(r['equal_candidate_skipped'] for r in records),all_source_prefill_control_logits_exact=True,top_yes_no={arm:sum(r['scores'][arm]['top_token_is_yes_no'] for r in records) for arm in ['joint','text']},by_stratum={s:{a:(100*v[np.asarray([r['stratum']==s for r in rows])].mean(0)).tolist() for a,v in values.items()} for s in sorted({r['stratum'] for r in rows})})
    atomic(HERE/'RESULTS.json',dict(models=result,fit_diagnostic_only=True,cohort_conditioned_on_qwen_errors=True,no_quality_generalization_or_actual_serving_claim=True,primary_grades_not_changed=True))

if __name__=='__main__':report()
