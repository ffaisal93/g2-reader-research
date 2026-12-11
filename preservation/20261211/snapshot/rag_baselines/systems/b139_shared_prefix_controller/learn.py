"""Train a stop/resume gate for each shared-prefix pipeline; select on development only."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import joblib
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from systems.b139_shared_prefix_controller.run import EXP,FAMILIES,ARMS,PROFILES,PREFIX,COST,atomic
from systems.b138_state_aware_cascade.canonical import key
from systems.b138_state_aware_cascade.signals import pack
from systems.b138_state_aware_cascade.learn import fit_head,predict
KEYS=['correct','factually_correct','complete'];MARGINS=[-.2,-.1,-.05,0.,.05,.1,.2,.4,1e9]
def records(family,rows):return [json.loads((EXP/'evaluation'/family/'records'/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text()) for r in rows]
def features(family,rows,values,prefix):
 lookup={r['id']:r for r in map(json.loads,(EXP/'data/generation.jsonl').read_text().splitlines())};out=[]
 for r,v in zip(rows,values):
  z=np.load(EXP/'evaluation'/family/'features'/prefix/(hashlib.sha256(r['id'].encode()).hexdigest()+'.npz'));out.append(pack(z['uncertainty'],z['hidden'],r['question'],v['answers'][prefix],lookup[r['id']]['original_chunks']))
 return np.asarray(out)
def labels(rows,values):
 assert all(r['cascade_split']!='confirmation' for r in rows)
 return np.array([[[float(json.loads((EXP/'canonical/judgments'/('anonymous__'+key(r['id'],v['answers'][arm])+'.json')).read_text())['judge'][k]) if v['answers'][arm].strip() else 0. for k in KEYS] for arm in ARMS] for r,v in zip(rows,values)])
def stop(pred,margin,eligible):return (np.asarray(pred).reshape(-1)>=margin)&np.asarray(eligible)
def main():
 threadpool_limits(4);assert not (EXP/'frozen/READY.json').exists();rows=list(map(json.loads,(EXP/'data/questions.jsonl').read_text().splitlines()));fit=[r for r in rows if r['cascade_split']=='fit'];cal=[r for r in rows if r['cascade_split']=='calibration'];summary={}
 for family in FAMILIES:
  vf=records(family,fit);vc=records(family,cal);yf=labels(fit,vf);yc=labels(cal,vc);ref=max(ARMS,key=lambda p:(yc[:,ARMS.index(p),:].mean(),yc[:,ARMS.index(p),0].mean(),-COST[p]));reference=yc[:,ARMS.index(ref),:].mean(0);options=[];diagnostics=[]
  for static in ['direct','visual']:
   scores=yc[:,ARMS.index(static),:].mean(0)
   if np.all(scores>=reference-.01):
    item={'profile':static,'prefix':static,'kind':'static','alpha':None,'margin':None,'calls':1.,'strict_factual_complete':scores.tolist(),'feasible':True,'exits':0,'cv_calls':1.};options.append((1.,-float(scores[0]),-float(scores.mean()),static,None,None,item))
  for profile in PROFILES:
   prefix=PREFIX[profile];pi=ARMS.index(prefix);fi=ARMS.index(profile);x=features(family,fit,vf,prefix);xc=features(family,cal,vc,prefix);eligible=np.array([bool(v['answers'][prefix].strip()) for v in vf]);ec=np.array([bool(v['answers'][prefix].strip()) for v in vc]);target=np.min(yf[:,pi,:]-yf[:,fi,:],axis=1)[:,None];groups=[r['source_group_id'] for r in fit];candidates=[]
   for kind in ['uncertainty','uncertainty_context','state_uncertainty_context','state_probe','context_tree']:
    for alpha in ([0.] if kind=='context_tree' else [10.,100.,1000.]):
     oof=np.zeros(len(fit))
     for tr,va in GroupKFold(n_splits=4).split(x,groups=groups):oof[va]=np.asarray(predict(fit_head(x[tr],target[tr],kind,alpha),x[va],kind)).reshape(-1)
     points=[];baseline=yf[:,fi,:].mean(0)
     for margin in MARGINS:
      exit=stop(oof,margin,eligible);scores=np.where(exit[:,None],yf[:,pi,:],yf[:,fi,:]).mean(0)
      if np.all(scores>=baseline-.01):points.append((float(np.where(exit,1.,COST[profile]).mean()),-float(scores[0]),-float(scores.mean())))
     point=min(points) if points else (COST[profile],-baseline[0],-baseline.mean());candidates.append((*point,float(np.mean((oof-target[:,0])**2)),kind,alpha))
   best=min(candidates);kind,alpha=best[-2:];model=fit_head(x,target,kind,alpha);pred=np.asarray(predict(model,xc,kind)).reshape(-1);frontier=[]
   for margin in MARGINS:
    exit=stop(pred,margin,ec);scores=np.where(exit[:,None],yc[:,pi,:],yc[:,fi,:]).mean(0);calls=float(np.where(exit,1.,COST[profile]).mean());feasible=np.all(scores>=reference-.01)
    item={'profile':profile,'prefix':prefix,'kind':kind,'alpha':alpha,'margin':margin,'calls':calls,'strict_factual_complete':scores.tolist(),'feasible':bool(feasible),'exits':int(exit.sum()),'cv_calls':best[0]};frontier.append(item)
    if feasible:options.append((calls,-float(scores[0]),-float(scores.mean()),profile,margin,model,item))
   diagnostics.append({'profile':profile,'selected_head':{'kind':kind,'alpha':alpha},'cv_candidates':[list(v) for v in candidates],'calibration_frontier':frontier})
  dest=EXP/'frozen'/family;dest.mkdir(parents=True,exist_ok=True);chosen=min(options,key=lambda v:(v[0],v[1],v[2],v[6]['kind']!='static',v[3],v[4] or 0)) if options else None
  if chosen:
   calls,_,_,profile,margin,model,item=chosen;head={'profile':profile,'prefix':PREFIX[profile],'model':model,'kind':item['kind'],'margin':margin,'reference_profile':ref};joblib.dump(head,dest/'head.joblib');promising=(calls<=COST[ref]) if item['kind']=='static' else calls<min(COST[ref],COST[profile])
  else:item={};promising=False
  summary[family]={'reference_profile':ref,'reference_strict_factual_complete':reference.tolist(),'selected':item,'promising':bool(promising),'fit':len(fit),'calibration':len(cal),'target':'minimum gain across strict correctness, factual correctness and completeness; no arbitrary metric weights','selection':'same13head classes, source-group CV, shared nine-margin grid, best static cal mean reference with every metric protected, no model-specific hand rules'};atomic(dest/'SELECTION.json',{'summary':summary[family],'profiles':diagnostics})
 if all(v['promising'] for v in summary.values()):atomic(EXP/'frozen/READY.json',{'models':summary,'frozen_unix':time.time(),'question_hash':hashlib.sha256((EXP/'data/questions.jsonl').read_bytes()).hexdigest(),'implementation_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},'quality_constraints':'each of strict correctness, factual correctness and completeness within1pp of one actual best-mean static calibration reference','confirmation_outcomes_used':False})
 else:atomic(EXP/'NEEDS_MORE_DEVELOPMENT.json',{'models':summary,'confirmation_outcomes_used':False})
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
