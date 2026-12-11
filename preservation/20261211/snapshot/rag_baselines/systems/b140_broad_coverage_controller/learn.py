"""Grouped-CV controller; calibrate on new natural sources with zero observed harm."""
import hashlib,json,time
import joblib,numpy as np
from sklearn.model_selection import GroupKFold
from systems.b138_state_aware_cascade.learn import fit_head,predict
from systems.b138_state_aware_cascade.signals import pack
from systems.b139_shared_prefix_controller.run import atomic,COST
from systems.b140_broad_coverage_controller.grade import EXP,ROOT
KEYS=['correct','factually_correct','complete']
def safe_threshold(pred,bad,eligible):
 unsafe=np.asarray(pred)[np.asarray(bad)&np.asarray(eligible)]
 if len(unsafe)==0:return -1e9
 worst=float(unsafe.max());above=np.asarray(pred)[np.asarray(eligible)&(np.asarray(pred)>worst)]
 if len(above)==0:return 1e9
 return worst+(float(above.min())-worst)/2.

def main():
 if (EXP/'frozen/READY.json').exists():raise RuntimeError('Already frozen: refuse to change a confirmed controller')
 rows=list(map(json.loads,(EXP/'data/generation.jsonl').read_text().splitlines()));mapping=json.loads((EXP/'paired/MAP.json').read_text());fit=np.array([r['cascade_split']=='fit' for r in rows]);cal=~fit;groups=np.array([r['source_group_id'] for r in rows]);ready=json.loads((ROOT/'experiments/b139_shared_prefix_controller/frozen/READY.json').read_text());results={}
 for family in ['q3','q35','gemma4_e4b']:
  x=[];delta=[];eligible=[];profile=ready['models'][family]['selected']['profile'];prefix=ready['models'][family]['selected']['prefix']
  for r in rows:
   stem=hashlib.sha256(r['id'].encode()).hexdigest();record=json.loads((EXP/'evaluation'/family/'records'/(stem+'.json')).read_text());features=np.load(EXP/'evaluation'/family/'features'/(stem+'.npz'));x.append(pack(features['uncertainty'],features['hidden'],r['question'],record['first_answer'],record['feature_chunks']));eligible.append(bool(record['first_answer'].strip()));m=mapping[family][r['id']]
   if m['equal']:delta.append([0.,0.,0.])
   else:
    j=json.loads((EXP/'paired/judgments'/(m['key']+'.json')).read_text())['judge'];delta.append([float(j[m['first_slot']][k])-float(j[m['full_slot']][k]) for k in KEYS])
  x=np.asarray(x);delta=np.asarray(delta);eligible=np.asarray(eligible);target=delta.min(1);bad=target<0;cost=COST[profile];candidates=[]
  for kind in ['uncertainty','uncertainty_context','state_uncertainty_context','state_probe','context_tree']:
   for alpha in ([0.] if kind=='context_tree' else [10.,100.,1000.]):
    oof=np.zeros(fit.sum());xf=x[fit];yf=target[fit];gf=groups[fit]
    for train,val in GroupKFold(4).split(xf,yf,gf):
     model=fit_head(xf[train],yf[train,None],kind,alpha);oof[val]=np.asarray(predict(model,xf[val],kind)).reshape(-1)
    margin=safe_threshold(oof,bad[fit],eligible[fit]);exit=(oof>=margin)&eligible[fit];assert not (exit&bad[fit]).any();calls=float(np.where(exit,1.,cost).mean());candidates.append({'kind':kind,'alpha':alpha,'cv_calls':calls,'cv_margin':margin,'cv_mse':float(np.mean((oof-yf)**2))})
  selected=min(candidates,key=lambda v:(v['cv_calls'],v['cv_mse'],v['kind'],v['alpha']));model=fit_head(x[fit],target[fit,None],selected['kind'],selected['alpha']);pred=np.asarray(predict(model,x[cal],selected['kind'])).reshape(-1)
  margin=safe_threshold(pred,bad[cal],eligible[cal]);exit=(pred>=margin)&eligible[cal];harms=int((exit&bad[cal]).sum());assert harms==0
  point={'margin':margin,'calls':float(np.where(exit,1.,cost).mean()),'exits':int(exit.sum()),'observed_any_metric_harms':harms,'delta_strict_factual_complete_pp':((delta[cal]*exit[:,None]).mean(0)*100).tolist()}
  dest=EXP/'frozen'/family;dest.mkdir(parents=True,exist_ok=True);head={'profile':profile,'reference_profile':profile,'prefix':prefix,'kind':selected['kind'],'model':model,'margin':point['margin'],'family':family,'selection':selected};joblib.dump(head,dest/'head.joblib');atomic(dest/'SELECTION.json',{'all_cv_candidates':candidates,'selected':selected,'calibration':point,'fit':int(fit.sum()),'calibration_n':int(cal.sum()),'calibration_allows_gains_to_offset_harms':False,'references_at_inference':False,'fresh_test_labels_used':False});results[family]={**point,'profile':profile,'kind':selected['kind'],'promising':point['calls']<=.95*cost}
  print(json.dumps({'family':family,**results[family]}),flush=True)
 manifest={'models':results,'source_hash':hashlib.sha256((EXP/'data/generation.jsonl').read_bytes()).hexdigest(),'frozen_unix':time.time(),'fit':int(fit.sum()),'calibration':int(cal.sum()),'reserved_96_or_80_outcomes_used':False,'all_models_promising':all(v['promising'] for v in results.values())};atomic(EXP/'frozen/READY.json',manifest)
if __name__=='__main__':main()
