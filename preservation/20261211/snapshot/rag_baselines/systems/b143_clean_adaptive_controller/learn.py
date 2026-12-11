"""Same data and head families for every VLM; select on target-style validation."""
import hashlib,json,time
import joblib,numpy as np
from sklearn.model_selection import GroupKFold
from systems.b138_state_aware_cascade.learn import fit_head,predict
from systems.b138_state_aware_cascade.signals import pack
from systems.b140_broad_coverage_controller.learn import safe_threshold,KEYS
from systems.b141_join_controller.learn import notes,fit_late,predict_late
from systems.b141_join_controller.signals import augment
from systems.b139_shared_prefix_controller.run import ROOT,atomic
DATA=ROOT/'experiments/b140_broad_coverage_controller';OLD=ROOT/'experiments/b139_shared_prefix_controller';JOIN=ROOT/'experiments/b141_join_controller';EXP=ROOT/'experiments/b143_clean_adaptive_controller'
def clean_cv(x,y,folds,kind,alpha,late):
 pred=np.zeros(len(y))
 for tr,va in folds:
  if late:
   model=fit_late(x[tr],y[tr],kind,alpha);pred[va]=predict_late({'kind':kind,'model':model},x[va])
  else:
   model=fit_head(x[tr],y[tr,None],kind,alpha);pred[va]=np.asarray(predict(model,x[va],kind)).reshape(-1)
 return float(np.mean((pred-y)**2))
def main():
 if (EXP/'frozen/READY.json').exists():raise RuntimeError('Already frozen; do not select again after confirmation')
 rows=list(map(json.loads,(EXP/'CLEAN_GENERATION.jsonl').read_text().splitlines()));mapping=json.loads((DATA/'paired/MAP.json').read_text());fit=np.array([r['cascade_split']=='fit' for r in rows]);cal=~fit;ready=json.loads((OLD/'frozen/READY.json').read_text());results={}
 for family in ['q3','q35','gemma4_e4b']:
  profile=ready['models'][family]['selected']['profile'];prefix=ready['models'][family]['selected']['prefix'];x=[];z=[];delta=[];eligible=[];total=[];saved_early=[];saved_join=[];feature_cost=[]
  for r in rows:
   stem=hashlib.sha256(r['id'].encode()).hexdigest();record=json.loads((DATA/'evaluation'/family/'records'/(stem+'.json')).read_text());a=np.load(DATA/'evaluation'/family/'features'/(stem+'.npz'));v=pack(a['uncertainty'],a['hidden'],r['question'],record['first_answer'],record['feature_chunks']);visual,text=notes(family,r,record);x.append(v);z.append(augment(v,r['question'],record['first_answer'],visual,text));eligible.append(bool(record['first_answer'].strip()));m=mapping[family][r['id']]
   if m['equal']:delta.append([0.,0.,0.])
   else:
    j=json.loads((DATA/'paired/judgments'/(m['key']+'.json')).read_text())['judge'];delta.append([float(j[m['first_slot']][k])-float(j[m['full_slot']][k]) for k in KEYS])
   if r['cascade_split']=='calibration':
    trace=record['trace'];total.append(sum(v['generation_gpu_seconds'] for v in trace));feature_cost.append(sum(v.get('feature_gpu_seconds',0.) for v in trace));saved_join.append(sum(v['generation_gpu_seconds'] for v in trace if v['stage']=='solve'));saved_early.append(sum(v['generation_gpu_seconds'] for v in trace if v['stage'] in (['solve'] if profile=='fusion' else ['locate','ground','solve'])))
  x=np.asarray(x);z=np.asarray(z);delta=np.asarray(delta);eligible=np.asarray(eligible);target=delta.min(1);bad=target<0;total=np.asarray(total);saved_early=np.asarray(saved_early);saved_join=np.asarray(saved_join);feature_cost=np.asarray(feature_cost)
  groups=np.array([r['source_group_id'] for r in rows]);folds=list(GroupKFold(4).split(x[fit],target[fit],groups[fit]));early_candidates=[];best_early=None;best_key=None
  for kind in ['uncertainty','uncertainty_context','state_uncertainty_context','state_probe','context_tree']:
   for alpha in ([0.] if kind=='context_tree' else [10.,100.,1000.]):
    model=fit_head(x[fit],target[fit,None],kind,alpha);pred=np.asarray(predict(model,x[cal],kind)).reshape(-1);margin=safe_threshold(pred,bad[cal],eligible[cal]);exit=(pred>=margin)&eligible[cal];assert not (exit&bad[cal]).any();mse=clean_cv(x[fit],target[fit],folds,kind,alpha,False);point={'kind':kind,'alpha':alpha,'margin':margin,'exits':int(exit.sum()),'saved_branch_gpu_seconds':float(saved_early[exit].sum()),'cv_mse':mse};early_candidates.append(point);rank=(-point['saved_branch_gpu_seconds'],mse,kind,alpha)
    if best_key is None or rank<best_key:best_key=rank;best_early=({'kind':kind,'model':model,'margin':margin,'profile':profile,'reference_profile':profile,'prefix':prefix,'family':family,'selection':point},exit)
  early,early_exit=best_early;join_candidates=[];best_join=None;best_key=None
  for kind in ['context_linear','context_pca','state_pca','state_probe','context_tree']:
   for alpha in ([0.] if kind=='context_tree' else [10.,100.,1000.]):
    model=fit_late(z[fit],target[fit],kind,alpha);head={'kind':kind,'model':model,'profile':profile,'context_dimension':62,'feature_version':'join_support24_v1'};pred=predict_late(head,z[cal]);margin=safe_threshold(pred,bad[cal],eligible[cal]&~early_exit);exit=(pred>=margin)&eligible[cal]&~early_exit;assert not (exit&bad[cal]).any();mse=clean_cv(z[fit],target[fit],folds,kind,alpha,True);point={'kind':kind,'alpha':alpha,'margin':margin,'exits':int(exit.sum()),'saved_branch_gpu_seconds':float(saved_join[exit].sum()),'cv_mse':mse};join_candidates.append(point);rank=(-point['saved_branch_gpu_seconds'],mse,kind,alpha)
    if best_key is None or rank<best_key:best_key=rank;head.update(margin=margin,enabled=bool(exit.any()));best_join=(head,exit)
  join,join_exit=best_join;exit=early_exit|join_exit;assert not (exit&bad[cal]).any();saved=float(saved_early[early_exit].sum()+saved_join[join_exit].sum()-feature_cost.sum());forecast=100*saved/total.sum();dest=EXP/'frozen'/family;dest.mkdir(parents=True,exist_ok=True);joblib.dump(early,dest/'early.joblib');joblib.dump(join,dest/'join.joblib');results[family]={'profile':profile,'early_kind':early['kind'],'join_kind':join['kind'],'early_exits':int(early_exit.sum()),'join_exits':int(join_exit.sum()),'n':int(cal.sum()),'observed_any_metric_harms':0,'delta_strict_factual_complete_pp':((delta[cal]*exit[:,None]).mean(0)*100).tolist(),'branch_gpu_saving_forecast_percent_after_known_feature_cost':float(forecast),'promising':bool(forecast>=5)};atomic(dest/'SELECTION.json',{'early_candidates':early_candidates,'join_candidates':join_candidates,'selected_early':early['selection'],'calibration':results[family],'quality_constraint':'zero observed any-metric harm; no gain-offsetting losses','selection_uses_test':False,'forecast_limit':'native calibration GPU-service branch savings; ignores cancellation benefits and charges measured post-generation feature cost; does not claim to predict all hook/serving overhead'});print(json.dumps({'family':family,**results[family]}),flush=True)
 atomic(EXP/'frozen/READY.json',{'models':results,'all_models_promising':all(v['promising'] for v in results.values()),'frozen_unix':time.time(),'source_hash':hashlib.sha256((DATA/'data/generation.jsonl').read_bytes()).hexdigest(),'fit':int(fit.sum()),'calibration':int(cal.sum()),'reserved_transfer_outcomes_used':False,'code_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'systems/b143_clean_adaptive_controller').glob('*.py')},'runtime_sha256':hashlib.sha256((ROOT/'systems/b143_clean_adaptive_controller/runtime.py').read_bytes()).hexdigest()})
if __name__=='__main__':main()
