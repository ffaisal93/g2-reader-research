"""Reuse existing evidence at its natural join, before buying the final solver."""
import hashlib,json
from pathlib import Path
import joblib,numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import ExtraTreesRegressor
from systems.b138_state_aware_cascade.learn import fit_head,predict
from systems.b138_state_aware_cascade.signals import pack
from systems.b140_broad_coverage_controller.learn import safe_threshold,KEYS
from systems.b139_shared_prefix_controller.run import ROOT,atomic,COST
from systems.b141_join_controller.signals import augment
DATA=ROOT/'experiments/b140_broad_coverage_controller';OLD=ROOT/'experiments/b139_shared_prefix_controller';EXP=ROOT/'experiments/b141_join_controller'
def select(x,kind):return x[:,:62] if kind.startswith('context') else x
def fit_late(x,y,kind,alpha):
 x=select(x,kind)
 if kind=='context_tree':return ExtraTreesRegressor(n_estimators=128,max_depth=4,min_samples_leaf=8,max_features=.7,random_state=141,n_jobs=4).fit(x,y)
 if kind in ['context_linear','state_probe']:return make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(x,y)
 return make_pipeline(StandardScaler(),PCA(n_components=min(16,len(x)-2,x.shape[1]),random_state=141),Ridge(alpha=alpha)).fit(x,y)
def predict_late(head,x):return np.asarray(head['model'].predict(select(x,head['kind']))).reshape(-1)
def notes(family,r,record):
 from systems.b104_visdom_reader.run_visdom import extract_sections
 if 'trace' in record:
  stages={v['stage']:v for v in record['trace']};visual=stages.get('ground',stages['prefix'])['answer'];text=stages['text']['answer']
 else:
  raw=json.loads((OLD/'evaluation'/family/'stages'/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text());visual=raw['visual_raw'] if record['profile']=='fusion' else raw['visual_evidence'];text=raw['fusion_text'] if record['profile']=='fusion' else raw['text_evidence']
 if record['profile']=='fusion':
  v=extract_sections(visual);visual=v['Evidence']+'\n'+v['Chain of Thought']
 return visual,text
def main():
 import time
 if (EXP/'frozen/READY.json').exists():raise RuntimeError('Already frozen: do not change a controller after confirmation')
 rows=list(map(json.loads,(DATA/'data/generation.jsonl').read_text().splitlines()));mapping=json.loads((DATA/'paired/MAP.json').read_text());fit=np.array([r['cascade_split']=='fit' for r in rows]);cal=~fit;groups=np.array([r['source_group_id'] for r in rows]);results={}
 for family in ['q3','q35','gemma4_e4b']:
  early=joblib.load(DATA/'frozen'/family/'head.joblib');x=[];z=[];delta=[];eligible=[]
  for r in rows:
   stem=hashlib.sha256(r['id'].encode()).hexdigest();record=json.loads((DATA/'evaluation'/family/'records'/(stem+'.json')).read_text());f=np.load(DATA/'evaluation'/family/'features'/(stem+'.npz'));a=pack(f['uncertainty'],f['hidden'],r['question'],record['first_answer'],record['feature_chunks']);v,t=notes(family,r,record);x.append(a);z.append(augment(a,r['question'],record['first_answer'],v,t));eligible.append(bool(record['first_answer'].strip()));m=mapping[family][r['id']]
   if m['equal']:delta.append([0.,0.,0.])
   else:
    j=json.loads((DATA/'paired/judgments'/(m['key']+'.json')).read_text())['judge'];delta.append([float(j[m['first_slot']][k])-float(j[m['full_slot']][k]) for k in KEYS])
  x=np.asarray(x);z=np.asarray(z);delta=np.asarray(delta);eligible=np.asarray(eligible);target=delta.min(1);bad=target<0;cost=COST[early['profile']];oof_early=np.zeros(fit.sum());folds=list(GroupKFold(4).split(x[fit],target[fit],groups[fit]))
  for train,val in folds:
   m=fit_head(x[fit][train],target[fit][train,None],early['kind'],early['selection']['alpha']);oof_early[val]=np.asarray(predict(m,x[fit][val],early['kind'])).reshape(-1)
  early_cv=(oof_early>=safe_threshold(oof_early,bad[fit],eligible[fit]))&eligible[fit];candidates=[]
  for kind in ['context_linear','context_pca','state_pca','state_probe','context_tree']:
   for alpha in ([0.] if kind=='context_tree' else [10.,100.,1000.]):
    oof=np.zeros(fit.sum())
    for train,val in folds:
     model=fit_late(z[fit][train],target[fit][train],kind,alpha);oof[val]=model.predict(select(z[fit][val],kind))
    margin=safe_threshold(oof,bad[fit],eligible[fit]&~early_cv);late=(oof>=margin)&eligible[fit]&~early_cv;calls=float(np.where(early_cv,1.,np.where(late,cost-1.,cost)).mean());candidates.append({'kind':kind,'alpha':alpha,'cv_calls':calls,'cv_margin':margin,'cv_mse':float(np.mean((oof-target[fit])**2))})
  best=min(candidates,key=lambda v:(v['cv_calls'],v['cv_mse'],v['kind'],v['alpha']));model=fit_late(z[fit],target[fit],best['kind'],best['alpha']);head={'kind':best['kind'],'model':model,'profile':early['profile'],'context_dimension':62,'feature_version':'join_support24_v1'};pred=predict_late(head,z[cal]);early_exit=(np.asarray(predict(early['model'],x[cal],early['kind'])).reshape(-1)>=early['margin'])&eligible[cal];margin=safe_threshold(pred,bad[cal],eligible[cal]&~early_exit);late_exit=(pred>=margin)&eligible[cal]&~early_exit;exit=early_exit|late_exit;assert not (exit&bad[cal]).any();head.update(margin=margin,enabled=bool(late_exit.any()));dest=EXP/'frozen'/family;dest.mkdir(parents=True,exist_ok=True);joblib.dump(early,dest/'early.joblib');joblib.dump(head,dest/'join.joblib');calls=float(np.where(early_exit,1.,np.where(late_exit,cost-1.,cost)).mean());results[family]={'profile':early['profile'],'kind':best['kind'],'early_exits':int(early_exit.sum()),'join_exits':int(late_exit.sum()),'calls':calls,'full_calls':cost,'observed_calibration_any_metric_harms':0,'calibration_delta_pp':((delta[cal]*exit[:,None]).mean(0)*100).tolist(),'promising':calls<=.95*cost};atomic(dest/'SELECTION.json',{'candidates':candidates,'selected':best,'calibration':results[family],'calibration_n':int(cal.sum()),'training_n':int(fit.sum())});print(json.dumps({'family':family,**results[family]}),flush=True)
 atomic(EXP/'frozen/READY.json',{'models':results,'frozen_unix':time.time(),'data_hash':hashlib.sha256((DATA/'data/generation.jsonl').read_bytes()).hexdigest(),'all_models_promising':all(v['promising'] for v in results.values()),'reserved_80_or_96_outcomes_used':False,'maximum_generative_calls':'same as fixed pipeline; evidence reuses existing branches; join gate only skips its final solver','code_sha256':{name:hashlib.sha256((ROOT/'systems/b141_join_controller'/name).read_bytes()).hexdigest() for name in ['signals.py','learn.py','runtime.py']}})
if __name__=='__main__':main()
