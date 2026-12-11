import json
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from systems.b266_source_supervised_cached_selector.data import HERE
from systems.b156_native_source_clean_policy.native import read,atomic

def main():
 out={}
 def qualified(v,j,r,indices):
  return bool((v[indices].sum(0)>=np.maximum(j[indices].sum(0),r[indices].sum(0))-.01*len(indices)).all() and v[indices].sum()>=max(j[indices].sum(),r[indices].sum()))
 for family in ['q3','q35']:
  labels={r['id']:r for r in read(HERE/'data'/(family+'.jsonl')) if r['split']=='calibration'};out[family]={}
  for mode in ['public','trained']:
   rows=[json.loads(p.read_text()) for p in sorted((HERE/'calibration'/family/mode).glob('*.json'))];assert len(rows)==128;p=np.asarray([r['probability_B'] for r in rows]);j=np.asarray([labels[r['id']]['grades']['joint'] for r in rows]);r=np.asarray([labels[r['id']]['grades']['full'] for r in rows]);valid=np.asarray([labels[x['id']]['source_labels_valid'] for x in rows]);sj=np.asarray([labels[x['id']]['source_grades']['joint'] if valid[i] else [0,0,0] for i,x in enumerate(rows)]);sr=np.asarray([labels[x['id']]['source_grades']['full'] if valid[i] else [0,0,0] for i,x in enumerate(rows)]);groups=[labels[x['id']]['source_group_id'] for x in rows];select,check=next(iter(GroupKFold(2).split(np.arange(128),groups=groups)));vs=select[valid[select]];vc=check[valid[check]];unique=np.unique(p[select]);grid=np.r_[-1e30,(unique[:-1]+unique[1:])/2,1e30];options=[]
   for tau in grid:
    use=p>tau;v=np.where(use[:,None],r,j);sv=np.where(use[:,None],sr,sj)
    if len(vs) and qualified(v,j,r,select) and qualified(sv,sj,sr,vs):options.append(dict(threshold=float(tau),legacy_sum=int(v[select].sum()),source_sum=int(sv[vs].sum()),refined=int(use[select].sum())))
   chosen=max(options,key=lambda v:(v['legacy_sum'],v['source_sum'],-v['refined'])) if options else None;profile=None
   if chosen:
    use=p>chosen['threshold'];v=np.where(use[:,None],r,j);sv=np.where(use[:,None],sr,sj);legacy_ok=qualified(v,j,r,check);source_ok=len(vc)>0 and qualified(sv,sj,sr,vc);gain=v[check].sum()>max(j[check].sum(),r[check].sum()) or (len(vc)>0 and sv[vc].sum()>max(sj[vc].sum(),sr[vc].sum()));profile=dict(threshold=chosen['threshold'],check_cases=len(check),check_refined=int(use[check].sum()),legacy_percent=(100*v[check].mean(0)).tolist(),legacy_joint=(100*j[check].mean(0)).tolist(),legacy_full=(100*r[check].mean(0)).tolist(),paired_source_check_cases=len(vc),source_percent=(100*sv[vc].mean(0)).tolist() if len(vc) else None,source_joint=(100*sj[vc].mean(0)).tolist() if len(vc) else None,source_full=(100*sr[vc].mean(0)).tolist() if len(vc) else None,preserves_both_protocols=bool(legacy_ok and source_ok),promising=bool(legacy_ok and source_ok and gain and 0<use[check].sum()<len(check)));atomic(HERE/'frozen'/family/(mode+'.json'),dict(threshold=chosen['threshold'],mode=mode,selection_ids=[rows[i]['id'] for i in select],check_ids=[rows[i]['id'] for i in check]))
   out[family][mode]=dict(development_check=profile,target_B_legacy_auc=float(roc_auc_score(r.sum(1)>j.sum(1),p)),mean_query_forward_gpu_seconds=float(np.mean([v['query_forward_gpu_seconds'] for v in rows])))
 atomic(HERE/'POLICY_RESULTS.json',dict(families=out,common_method_promising=all(v['trained']['development_check'] and v['trained']['development_check']['promising'] for v in out.values()),legacy_full_validation_population_preserved=True,source_unknown_not_dropped_from_legacy_scores=True,source_coverage_explicit=True,not_untouched_evaluation=True,no_end_to_end_cost_claim=True))
if __name__=='__main__':main()
