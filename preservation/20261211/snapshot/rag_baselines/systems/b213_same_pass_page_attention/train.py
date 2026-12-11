"""FIT-grouped tiny page/action readouts; CAL gates, no confirmation access."""
import json,time,hashlib
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from systems.b213_same_pass_page_attention.probe import HERE,ROOT
from systems.b156_native_source_clean_policy.native import atomic
from systems.b201_decision_value.train import labels,best_prefix
KEYS=['correct','factually_correct','complete'];BANK=ROOT/'experiments/b194_joint_reuse_value'

def load(split,f):
 paths=sorted((HERE/'features'/split/f).glob('*.json'));meta=[json.loads(p.read_text()) for p in paths];pages=[];global_features={k:[] for k in ['attention','state','combined']};targets=[]
 for p in paths:
  with np.load(p.with_suffix('.npz')) as z:
   a=z['attention'];r=z['retrieval'];d=z['document_equivalence'];h=z['prefill_hidden'];s=np.concatenate([a,d@a,r],axis=1);pages.append(s);targets.append(z['target']);av=np.concatenate([a.reshape(-1),r.reshape(-1),d.reshape(-1)]);hv=np.concatenate([h,r.reshape(-1),d.reshape(-1)]);global_features['attention'].append(av);global_features['state'].append(hv);global_features['combined'].append(np.concatenate([av,h]))
 return paths,meta,np.asarray(pages),np.asarray(targets),{k:np.asarray(v) for k,v in global_features.items()}
def pagefit(x,y,c,balanced):
 scale=StandardScaler().fit(x.reshape(-1,x.shape[-1]));model=LogisticRegression(C=c,class_weight='balanced' if balanced else None,max_iter=400,solver='liblinear',random_state=213).fit(scale.transform(x.reshape(-1,x.shape[-1])),y.reshape(-1));return dict(scale=scale,model=model)
def pagepredict(bundle,x):return bundle['model'].predict_proba(bundle['scale'].transform(x.reshape(-1,x.shape[-1])))[:,1].reshape(len(x),5)
def bitmask(p):
 b=p>=.5;empty=~b.any(1);b[empty,p[empty].argmax(1)]=True;return b,np.min(np.where(b,p,1-p),axis=1)
def safe_coverage(prob,target):
 bits,confidence=bitmask(prob);ok=(bits==target).all(1);choices=[]
 for tau in [1e30,*np.unique(confidence).tolist()]:
  use=confidence>=tau
  if not ((~ok)&use).any():choices.append((int(use.sum()),float(tau)))
 return max(choices,key=lambda v:(v[0],v[1])),bits,confidence,ok

def valuefit(x,y,alpha,balanced):
 scale=StandardScaler().fit(x);weights=None
 if balanced:
  sign=np.sign(y.sum(1));counts={s:max(1,int((sign==s).sum())) for s in [-1,0,1]};weights=np.array([len(y)/(3*counts[s]) for s in sign])
 model=Ridge(alpha=alpha).fit(scale.transform(x),y,sample_weight=weights);return dict(scale=scale,model=model)
def valuepredict(bundle,x):return bundle['model'].predict(bundle['scale'].transform(x))

def main():
 while not all(len(list((HERE/'features'/s/f).glob('*.json')))==n for s,n in [('fit',512),('calibration',128)] for f in ['q3','q35']):time.sleep(25)
 atomic(HERE/'READOUT_PROTOCOL.json',dict(created_unix=time.time(),confirmation_loaded=False,models='Same algorithms and hyperparameter grids per backbone; only same-prefill attention, first hidden state and retrieval-local numeric features.',page_grid=dict(C=[.01,.1,1.,10.],class_weight=['uniform','balanced']),page_selection='FIT paper-grouped OOF maximum zero-observed-mask-error confidence coverage; tie lower binary logloss. CAL sets confidence cutoff.',value_grid=dict(alpha=[100.,1000.,10000.],features=['attention','state','combined'],weights=['uniform','inverse gain-sign frequency']),value_selection='FIT paper-grouped OOF maximum sum of three nonnegative gains with <=half continued; tie fewer continued then MSE. No PCA, preserving supervised state directions.',cost='Forecast only. Actual streaming and cancelled-work cost must be measured before promotion.'))
 results={}
 for f in ['q3','q35']:
  paths,rows,px,target,gx=load('fit',f);cp,cr,cpx,ct,cgx=load('calibration',f);groups=[r['source_group_id'] for r in rows];folds=list(GroupKFold(5).split(np.arange(len(rows)),groups=groups));trials=[]
  for c in [.01,.1,1.,10.]:
   for balanced in [False,True]:
    pred=np.zeros(target.shape,dtype=float)
    for tr,va in folds:pred[va]=pagepredict(pagefit(px[tr],target[tr],c,balanced),px[va])
    (coverage,tau),bits,confidence,ok=safe_coverage(pred,target);p=pred.clip(1e-7,1-1e-7);loss=float(-(target*np.log(p)+(1-target)*np.log(1-p)).mean());trials.append(dict(C=c,balanced=balanced,fit_oof_safe_coverage=coverage,fit_oof_exact=float(ok.mean()),logloss=loss))
  best=max(trials,key=lambda v:(v['fit_oof_safe_coverage'],-v['logloss']));bundle=pagefit(px,target,best['C'],best['balanced']);folder=HERE/'readouts'/f;folder.mkdir(parents=True,exist_ok=True);joblib.dump(bundle,folder/'page.joblib');prob=pagepredict(bundle,cpx);(n,tau),bits,confidence,ok=safe_coverage(prob,ct);fast=confidence>=tau
  page_result=dict(selected=best,trials=trials,cal_exact_mask_accuracy=float(ok.mean()),cal_fast_count=n,confidence_threshold=tau,cal_fast_mask_errors=int((fast&~ok).sum()))
  records=[json.loads((BANK/'states/fit'/f/p.name).read_text()) for p in paths];cg_records=[json.loads((BANK/'states/calibration'/f/p.name).read_text()) for p in cp];g=labels(BANK,'fit',f,records);cg=labels(BANK,'calibration',f,cg_records);y=g[:,1]-g[:,0];vtrials=[]
  for kind,x in gx.items():
   for alpha in [100.,1000.,10000.]:
    for balanced in [False,True]:
     prediction=np.zeros_like(y,dtype=float)
     for tr,va in folds:prediction[va]=valuepredict(valuefit(x[tr],y[tr],alpha,balanced),x[va])
     gain,routes=best_prefix(prediction.mean(1),y,len(y)//2);vtrials.append(dict(kind=kind,alpha=alpha,balanced=balanced,fit_oof_gain=gain,fit_oof_routes=routes,mse=float(np.mean((prediction-y)**2))))
  vb=max(vtrials,key=lambda v:(v['fit_oof_gain'],-v['fit_oof_routes'],-v['mse']));value=valuefit(gx[vb['kind']],y,vb['alpha'],vb['balanced']);joblib.dump(value,folder/'value.joblib');scores=valuepredict(value,cgx[vb['kind']]).mean(1)
  jgpu=np.array([r['generation']['generation_gpu_seconds'] for r in cg_records]);jwall=np.array([r['generation']['wall_seconds'] for r in cg_records]);stagegpu=np.array([[v['generation_gpu_seconds'] for v in r['continuation_trace']] for r in cg_records]);stagewall=np.array([[v['wall_seconds'] for v in r['continuation_trace']] for r in cg_records]);prefix=np.array([r['generation']['wall_seconds'] for r in cr]);refgpu=jgpu+stagegpu.sum(1);refwall=np.maximum(jwall,stagewall[:,:3].sum(1))+stagewall[:,3];floor=np.maximum(cg[:,0].sum(0),cg[:,1].sum(0))-.01*len(cr);options=[]
  unique=np.unique(scores)
  for threshold in [1e30,-1e30,*((unique[:-1]+unique[1:])/2).tolist()]:
   use=scores>threshold;grades=np.where(use[:,None],cg[:,1],cg[:,0]);delta=(grades-cg[:,0]).sum(0);inspect_gpu=stagegpu.sum(1)-fast*stagegpu[:,:2].sum(1);inspect_wall=stagewall[:,:3].sum(1)-fast*stagewall[:,:2].sum(1);gpu=jgpu*1.005+use*inspect_gpu;wall=np.where(use,np.maximum(jwall,prefix+inspect_wall)+stagewall[:,3],jwall)*1.005
   if (delta>=0).all() and (grades.sum(0)>=floor).all() and gpu.sum()<=.95*refgpu.sum() and wall.sum()<=.95*refwall.sum():options.append(dict(threshold=float(threshold),continued=int(use.sum()),fast_ground=int((use&fast).sum()),gain=int(delta.sum()),delta_vs_joint_counts=delta.tolist(),quality_percent=dict(zip(KEYS,(100*grades.mean(0)).tolist())),forecast_gpu_saving_percent=float(100*(1-gpu.sum()/refgpu.sum())),forecast_response_saving_percent=float(100*(1-wall.sum()/refwall.sum())),forecast_gpu_sum=float(gpu.sum())))
  chosen=max(options,key=lambda v:(v['gain'],-v['forecast_gpu_sum'])) if options else None
  results[f]=dict(page=page_result,value=dict(selected=vb,trials=vtrials,calibration=chosen),incremental_value=bool(chosen and chosen['gain']>0),actual_streaming_cost_not_measured=True)
  np.savez_compressed(folder/'CAL.npz',ids=np.array([r['id'] for r in cr]),page_probability=prob,fast=fast,predicted_masks=bits,value_score=scores,grades=cg)
  atomic(folder/'RESULTS.json',results[f]);print(json.dumps(dict(family=f,result=results[f])),flush=True)
 atomic(HERE/'RESULTS.json',dict(families=results,calibration_only=True,confirmation_used=False,verified_success=False))
if __name__=='__main__':main()
