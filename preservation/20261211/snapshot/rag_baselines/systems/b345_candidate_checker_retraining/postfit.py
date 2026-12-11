"""FIT-only heads and CAL-only feature/threshold choice; benchmark stays unseen."""
import argparse,json,time
import numpy as np
from systems.b345_candidate_checker_retraining.common import *

def primary_quality(row,body):
 from systems.b138_state_aware_cascade.canonical import key
 if not body.strip():return [0,0,0]
 p=BASE/'teacher/primary'/(key(row['id'],body)+'.json');v=json.loads(p.read_text())
 assert v.get('finish_reason','stop')=='stop' and all(type(v['judge'][k]) is bool for k in KEYS)
 return [int(v['judge'][k]) for k in KEYS]

def main(key):
 import torch
 from sklearn.linear_model import LogisticRegression,Ridge
 from systems.b345_candidate_checker_retraining.teacher import training_rows
 rows=training_rows(key);roles=arms(key);family=base_family(key);s=spec(key);fit=np.array([r['split']=='fit' for r in rows]);cal=~fit
 assert fit.sum()==234 and cal.sum()==134
 actors=[actor(r,family) for r in rows];folder=HERE/'training'/key;profiles=[]
 for feature in ['adapted','frozen']:
  hidden=[];sx=[];sy=[];sw=[];dx=[];dy=[];dw=[];pair_contexts=0
  for i,row in enumerate(rows):
   meta=json.loads((HERE/'features'/key/stem(row)).read_text());assert meta['feature_sha256']==sha((HERE/'features'/key/stem(row)).with_suffix('.npz'))
   z=np.load((HERE/'features'/key/stem(row)).with_suffix('.npz'))[feature]
   h=np.array([z[meta['arm_indices'][a]] for a in roles],dtype=np.float64);hidden.append(h)
   if not fit[i]:continue
   enabled=[j for j,a in enumerate(roles) if row['supervision_enabled'][a]]
   for j in enabled:sx.append(h[j]);sy.append(row['quality'][roles[j]]);sw.append(1/len(enabled))
   pairs=[(j,k) for j in enabled for k in enabled if j!=k];pair_contexts+=bool(pairs)
   for j,k in pairs:dx.append(h[j]-h[k]);dy.append(np.asarray(row['quality'][roles[j]])-row['quality'][roles[k]]);dw.append(1/len(pairs))
  h=np.asarray(hidden);x=np.asarray(sx);y=np.asarray(sy);assert len(dx)>=100,(key,'insufficient rank pairs',len(dx))
  center=x.mean(0);scale=float(np.sqrt(np.mean((x-center)**2)));assert scale>0
  sample=np.asarray(sw);sample*=len(sample)/sample.sum();w=[];b=[]
  for j in range(3):
   assert len(np.unique(y[:,j]))==2,(key,feature,'single quality class',j)
   lr=LogisticRegression(C=1,solver='lbfgs',max_iter=2000,tol=1e-8,random_state=297);lr.fit((x-center)/scale,y[:,j],sample_weight=sample);assert lr.n_iter_[0]<2000
   coef=lr.coef_[0]/scale;w.append(coef);b.append(float(lr.intercept_[0]-coef@center))
  w=np.asarray(w);b=np.asarray(b);torch.save(dict(weight=torch.tensor(w,dtype=torch.float64),bias=torch.tensor(b,dtype=torch.float64)),folder/(feature+'_source_head.pt'))
  dx=np.asarray(dx);dy=np.asarray(dy);scale_pair=float(np.sqrt(np.mean(np.sum(dx*dx,1))));assert scale_pair>0
  sample=np.asarray(dw);sample*=pair_contexts/sample.sum();ridge=Ridge(alpha=1,fit_intercept=False,solver='cholesky');ridge.fit(dx/scale_pair,dy,sample_weight=sample);rw=ridge.coef_/scale_pair
  torch.save(dict(weight=torch.tensor(rw,dtype=torch.float64),bias=torch.zeros(3,dtype=torch.float64)),folder/(feature+'_rank_head.pt'))
  probabilities=1/(1+np.exp(-np.clip(h@w.T+b,-50,50)));ranks=(h@rw.T).mean(2)
  initial=[roles.index(a) for a in s['initial']];refined=roles.index({'joint':'refined','visual':'dr_visual','visual_text':'dr_visual_text'}[s['refine']])
  labels=np.array([[primary_quality(r,a['answers'][role]) for role in roles] for r,a in zip(rows,actors)])
  selected=[]
  for i,a in enumerate(actors):
   available=[initial[0]]+[j for j in initial[1:] if a['answers'][roles[j]].strip()]
   selected.append(max(available,key=lambda j:(ranks[i,j],-initial.index(j))))
  selected=np.asarray(selected);gap=probabilities[np.arange(len(rows)),selected].min(1)
  values=np.unique(gap[cal]);thresholds=[0.]+[float(lo+(hi-lo)/2) for lo,hi in zip(values[:-1],values[1:])]+[float(values[-1]+1)]
  for threshold in thresholds:
   expanded=gap<threshold;choice=selected.copy()
   for i,a in enumerate(actors):
    if not expanded[i]:continue
    options=[j for j in initial+[refined] if a['answers'][roles[j]].strip()] or [initial[0]]
    choice[i]=max(options,key=lambda j:(ranks[i,j],-(initial+[refined]).index(j)))
   counts=labels[np.arange(len(rows)),choice][cal].sum(0)
   profiles.append(dict(feature=feature,threshold=threshold,counts=counts.tolist(),refinements=int(expanded[cal].sum()),source_examples=len(x),ranking_pairs=len(dx)))
 chosen=max(profiles,key=lambda p:(sum(p['counts']),p['counts'][0],-p['refinements'],p['feature']=='frozen',-p['threshold']))
 feature=chosen['feature'];config=dict(family=key,feature=feature,threshold=chosen['threshold'],adapter=str(folder/'adapter'),adapter_sha256=sha(folder/'adapter/adapter_model.safetensors'),absolute_head=str(folder/(feature+'_source_head.pt')),absolute_sha256=sha(folder/(feature+'_source_head.pt')),ranking_head=str(folder/(feature+'_rank_head.pt')),ranking_sha256=sha(folder/(feature+'_rank_head.pt')),view=s['view'],variant=variant(key),base_family=family,training_arms=roles,calibration_questions=134,no_benchmark_fitting=True)
 atomic(config_path(key),config);atomic(folder/'CALIBRATION.json',dict(chosen=chosen,profiles=profiles,selection='CAL Avg3 then strict correctness, then fewer refinements; no benchmark outcomes'))
 atomic(HERE/'frozen'/(key+'_FROZEN.json'),dict(complete=True,config_sha256=sha(config_path(key)),no_benchmark_fitting=True,unix=time.time()))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);main(p.parse_args().family)
