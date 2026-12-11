"""Read-only diagnostic; primary order/threshold fixed before collection."""
import json, hashlib
import numpy as np
from systems.b156_native_source_clean_policy.native import read, atomic
from systems.b276_unanchored_cached_choice.run import HERE, DATA, FAMILIES

def report(limit=64):
    rows=read(DATA/'INPUTS.jsonl')[:limit];mapping=json.loads((DATA/'teacher/MAP.json').read_text());result={}
    def grades(f,arm):
        return np.asarray([[int(json.loads((DATA/'teacher/primary'/(mapping[f+'::'+arm+'::'+r['id']]+'.json')).read_text())['judge'][k]) for k in ['correct','factually_correct','complete']] for r in rows])
    for family in FAMILIES:
        records=[json.loads((HERE/'records'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text()) for r in rows]
        assert all(r['root_answer_byte_exact'] for r in records)
        j=grades(family,'joint_neutral');t=grades(family,'text_neutral');result[family]=dict(n=len(rows),joint_percent=(100*j.mean(0)).tolist(),text_percent=(100*t.mean(0)).tolist(),policies={})
        for mode in ['source_only','draft_history']:
            choices={}
            for order in ['joint_first','text_first']:
                p=np.asarray([r['decisions'][mode][order]['probability_B'] for r in records]);take_text=(p>.5) if order=='joint_first' else (p<=.5);choices[order]=take_text;v=np.where(take_text[:,None],t,j)
                result[family]['policies'][mode+'::'+order]=dict(percent=(100*v.mean(0)).tolist(),text_choices=int(take_text.sum()),repairs_vs_joint=((v-j)>0).sum(0).tolist(),harms_vs_joint=((v-j)<0).sum(0).tolist(),mean_query_gpu_seconds=float(np.mean([r['decisions'][mode][order]['query_gpu_seconds'] for r in records])),top_token_AB=sum(r['decisions'][mode][order]['top_token_is_AB'] for r in records),primary=mode=='source_only' and order=='joint_first')
            result[family][mode+'_order_disagreements']=int((choices['joint_first']!=choices['text_first']).sum())
            margin=[]
            for r in records:
                forward=r['decisions'][mode]['joint_first']['ab_logits'];reverse=r['decisions'][mode]['text_first']['ab_logits'];margin.append((forward[1]-forward[0])-(reverse[1]-reverse[0]))
            take_text=np.asarray(margin)>0;v=np.where(take_text[:,None],t,j)
            result[family]['policies'][mode+'::order_balanced_secondary']=dict(percent=(100*v.mean(0)).tolist(),text_choices=int(take_text.sum()),repairs_vs_joint=((v-j)>0).sum(0).tolist(),harms_vs_joint=((v-j)<0).sum(0).tolist(),mean_query_gpu_seconds=float(np.mean([sum(r['decisions'][mode][o]['query_gpu_seconds'] for o in ['joint_first','text_first']) for r in records])),primary=False,secondary_rule_registered_after_technical_logits_before_quality_readout=True)
        result[family]['mean_snapshot_copy_gpu_seconds']=float(np.mean([r['prefix_copy_gpu_seconds'] for r in records]))
    atomic(HERE/'RESULTS.json',dict(models=result,training_only_diagnostic=True,cohort_conditioned_on_qwen_errors=True,threshold_frozen_at_half=True,no_selection_of_order_or_cache_by_check_scores=True,no_actual_warm_serving_or_generalization_claim=True))

if __name__=='__main__':report()
