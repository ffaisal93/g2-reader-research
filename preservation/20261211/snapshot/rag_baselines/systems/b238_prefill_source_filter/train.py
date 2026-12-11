"""Gold-source supervised page filtering from existing same-prefill features."""
import json,time
import numpy as np,joblib
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
from systems.b213_same_pass_page_attention.train import load,pagefit,pagepredict
from systems.b213_same_pass_page_attention.probe import ROOT
from systems.b156_native_source_clean_policy.native import read,atomic
HERE=ROOT/'experiments/b238_prefill_source_filter';SOURCE=ROOT/'experiments/b156_native_source_clean_policy'
def targets(split,rows):
 source={r['id']:r for r in read(SOURCE/'splits'/split/'generation.jsonl')};return np.array([[int(p['document_id']==source[r['id']]['document_id']) for p in source[r['id']]['candidate_pages']] for r in rows]),[source[r['id']] for r in rows]
def action(prob,source):
 masks=[];confidence=[]
 for p,r in zip(prob,source):
  docs=[v['document_id'] for v in r['candidate_pages']];groups=list(dict.fromkeys(docs));means=[float(p[np.array([d==g for d in docs])].mean()) for g in groups];g=groups[int(np.argmax(means))];mask=np.array([d==g for d in docs]);c=min(float(p[mask].min()),float((1-p[~mask]).min()) if (~mask).any() else 1.);masks.append(mask);confidence.append(c)
 return np.asarray(masks),np.asarray(confidence)
def coverage(conf,ok,errors):
 choices=[]
 for tau in [1e30,*np.unique(conf).tolist()]:
  use=conf>=tau
  if ((~ok)&use).sum()<=errors:choices.append(dict(threshold=float(tau),accepted=int(use.sum()),errors=int(((~ok)&use).sum())))
 return max(choices,key=lambda r:(r['accepted'],-r['errors'],r['threshold']))
def main():
 atomic(HERE/'PROTOCOL.json',dict(created_unix=time.time(),hypothesis='Previous page probes imitated LOCATE outputs polluted by parser fallback. Train against actual training-document membership instead.',features='Existing readonly last-query visual attention and retrieval-local rank/score/document-equality numeric features. No target document ID, source group ID, gold answer or family label is an input.',label_only='A page is positive iff its retrieved source matches the QA training source. Actual source IDs are used only to construct training/CAL labels; never by prediction.',algorithm='Same grid and FIT target-paper GroupKFold selection for both backbones. Predict per-page relevance, pool within actually retrieved source groups, select top group. CAL sets an abstention threshold; uncertain cases must fall back.',no_new_language_model_call=True,confirmation_used=False,no_answer_quality_or_cost_claim=True))
 result={}
 for f in ['q3','q35']:
  _,rows,x,_,_=load('fit',f);_,cr,cx,_,_=load('calibration',f);y,source=targets('fit',rows);cy,csource=targets('calibration',cr);groups=[r['source_group_id'] for r in rows];folds=list(GroupKFold(5).split(x,groups=groups));trials=[]
  for c in [.01,.1,1.,10.]:
   for balanced in [False,True]:
    p=np.zeros_like(y,dtype=float)
    for tr,va in folds:p[va]=pagepredict(pagefit(x[tr],y[tr],c,balanced),x[va])
    masks,conf=action(p,source);ok=(masks==y).all(1);trials.append(dict(C=c,balanced=balanced,fit_group_cv_source_accuracy=float(ok.mean()),fit_group_cv_page_average_precision=float(average_precision_score(y.reshape(-1),p.reshape(-1))),fit_zero_error_coverage=coverage(conf,ok,0)['accepted']))
  best=max(trials,key=lambda r:(r['fit_group_cv_source_accuracy'],r['fit_group_cv_page_average_precision']));b=pagefit(x,y,best['C'],best['balanced']);folder=HERE/f;folder.mkdir(parents=True,exist_ok=True);joblib.dump(b,folder/'source.joblib');p=pagepredict(b,cx);masks,conf=action(p,csource);ok=(masks==cy).all(1);rankone=np.array([[int(v['document_id']==r['candidate_pages'][0]['document_id']) for v in r['candidate_pages']] for r in csource]);baseline=(rankone==cy).all(1);z=coverage(conf,ok,0);one=coverage(conf,ok,1);result[f]=dict(selected=best,trials=trials,calibration_cases=len(cr),source_visible_cases=int(cy.any(1).sum()),cal_source_exact_mask_accuracy=float(ok.mean()),top_retrieved_document_accuracy=float(baseline.mean()),zero_observed_source_error_gate=z,at_most_one_observed_source_error_gate=one,not_a_population_risk_guarantee=True);np.savez_compressed(folder/'CAL.npz',ids=np.array([r['id'] for r in cr]),page_probability=p,selected_mask=masks,confidence=conf,gold_mask_labels_only=cy);atomic(folder/'RESULTS.json',result[f]);print(json.dumps(dict(family=f,result=result[f])),flush=True)
 atomic(HERE/'RESULTS.json',dict(families=result,confirmation_used=False,potential_only=True,actual_answer_quality_not_tested=True,actual_end_to_end_cost_not_measured=True))
if __name__=='__main__':main()
