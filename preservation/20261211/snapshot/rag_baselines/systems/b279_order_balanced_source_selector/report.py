"""Source-separated development readout, keep all metrics separate."""
import hashlib,json
import numpy as np
from systems.b279_order_balanced_source_selector.data import HERE
from systems.b276_unanchored_cached_choice.run import FAMILIES,HERE as CONTROL
from systems.b156_native_source_clean_policy.native import read,atomic

def report():
    result={}
    for family in FAMILIES:
        rows=read(HERE/'data'/(family+'.jsonl'));result[family]={}
        for split,native in [('fit',True),('fit',False),('check',True)]:
            selected=[r for r in rows if r['split']==split and r['native']==native];records=[json.loads((HERE/'evaluation'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text()) for r in selected];j=np.asarray([r['quality']['joint'] for r in selected]);t=np.asarray([r['quality']['text'] for r in selected]);take=np.asarray([r['choose_text'] for r in records]);policy=np.where(take[:,None],t,j);values=dict(joint=j,text=t,trained=policy)
            if native:
                base=[]
                for r in selected:
                    v=json.loads((CONTROL/'records'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text())['decisions']['source_only'];a=v['joint_first']['ab_logits'];b=v['text_first']['ab_logits'];base.append((a[1]-a[0])-(b[1]-b[0])>0)
                values['public_order_balanced']=np.where(np.asarray(base)[:,None],t,j)
            result[family][split+('_native' if native else '_human_chart')]=dict(n=len(selected),percent={a:(100*v.mean(0)).tolist() for a,v in values.items()},avg3={a:float(100*v.mean()) for a,v in values.items()},text_choices=int(take.sum()),repairs_vs_joint=((policy-j)>0).sum(0).tolist(),harms_vs_joint=((policy-j)<0).sum(0).tolist(),mean_query_gpu_seconds=float(np.mean([sum(v['query_gpu_seconds'] for v in r['scores'].values()) for r in records])))
    atomic(HERE/'RESULTS.json',dict(models=result,native_check_held_out_from_weights=True,all_retrieved_source_document_ids_disjoint_between_native_fit_and_check=True,previous_zero_shot_cohort_already_observed_not_fresh_confirmation=True,no_actual_warm_serving_or_full_benchmark_claim=True))

if __name__=='__main__':report()
