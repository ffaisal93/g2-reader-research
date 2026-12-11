"""Fit on development outcomes only; confirmation outcomes are never loaded here."""
import json,hashlib,re,time
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
import joblib
from systems.b137_adaptive_solver_pilot.features import EXP,FAMILIES,ARMS,load_rows
from systems.b126_b116_text_supplement.run import atomic
EMB={str(q):v for i in range(8) for z in [np.load(EXP/f'data/embeddings_{i}.npz')] for q,v in zip(z['ids'],z['embeddings'])}
KEYS=['correct','factually_correct','complete']
def judgments(f,ids):
 out={}
 for arm in ['direct',*ARMS]:
  out[arm]=np.array([[int(json.loads((EXP/'evaluation'/f/arm/'judgments'/f'b137_{f}_{arm}__{q}.json').read_text())['judge'][k]) for k in KEYS] for q in ids],float)
 return out

def states(f,rows):
 out=[]
 for r in rows:
  v=json.loads((EXP/'evaluation'/f/'stages'/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text());out.append({**v,'question':r['question'],'family':f})
 return out

def numeric(v,mode,alt):
 texts=[v['question'],v['direct']]
 if mode!='early':texts += [v['visual_evidence'],v['text_evidence']]
 if mode=='candidate':texts += [v['preserve'],v[alt]]
 features=[]
 for t in texts:
  words=re.findall(r'\w+',t.lower());features += [min(len(words),1000)/1000,min(len(t),5000)/5000,len(re.findall(r'\d',t))/max(len(t),1),float(bool(re.search(r'not found|cannot|unable|insufficient|no data',t,re.I))),len(re.findall(r'[.!?]',t))/100]
 for i in range(len(texts)):
  for j in range(i):
   a=set(re.findall(r'\w+',texts[i].lower()));b=set(re.findall(r'\w+',texts[j].lower()));features.append(len(a&b)/max(len(a|b),1))
 return features

class Encoder:
 def __init__(self,kind,mode,alt):self.kind=kind;self.mode=mode;self.alt=alt
 def raw(self,v):
  pieces=['Question: '+v['question'],'Draft: '+v['direct']]
  if self.mode!='early':pieces+=['Visual facts: '+v['visual_evidence'],'Text facts: '+v['text_evidence']]
  if self.mode=='candidate':pieces+=['Candidate A: '+v['preserve'],'Candidate B: '+v[self.alt]]
  return '\n'.join(pieces)
 def fit(self,values):
  if self.kind=='sparse':
   self.vectorizer=TfidfVectorizer(ngram_range=(1,2),max_features=18000,sublinear_tf=True,min_df=1);self.vectorizer.fit([self.raw(v) for v in values])
  return self
 def transform(self,values):
  nums=np.array([numeric(v,self.mode,self.alt) for v in values])
  if self.kind=='sparse':return sparse.hstack([self.vectorizer.transform([self.raw(v) for v in values]),sparse.csr_matrix(nums)],format='csr')
  names=['question','draft']+([] if self.mode=='early' else ['visual','text'])+(['preserve',self.alt] if self.mode=='candidate' else [])
  vectors=np.array([np.concatenate([EMB[v['family']+'::'+v['id']+'::'+name] for name in names]) for v in values]);return np.hstack([vectors,nums])

def fit_reg(values,y,kind,mode,alt,alpha):
 enc=Encoder(kind,mode,alt).fit(values);x=enc.transform(values);model=Ridge(alpha=alpha,solver='lsqr' if kind=='sparse' else 'auto').fit(x,y);return {'encoder':enc,'model':model}
def predict(model,values):return model['model'].predict(model['encoder'].transform(values))
def oof(values,y,groups,kind,mode,alt,alpha):
 out=np.zeros_like(y,dtype=float)
 for train,val in GroupKFold(n_splits=4).split(np.arange(len(values)),groups=groups):
  m=fit_reg([values[i] for i in train],y[train],kind,mode,alt,alpha);out[val]=predict(m,[values[i] for i in val])
 return out

def main():
 ready=EXP/'frozen/READY.json'
 if ready.exists():print('Frozen learners already exist. Refusing to retune.');return
 rows=[r for r in load_rows() if r['pilot_split']=='development'];assert len(rows)==128
 ids=[r['id'] for r in rows];groups=[r['document_id'] for r in rows];results={};start=time.perf_counter()
 for f in FAMILIES:
  v=states(f,rows);j=judgments(f,ids);utility={a:x.mean(axis=1) for a,x in j.items()};y=np.column_stack([utility[a] for a in ARMS]);bestfixed=max(ARMS,key=lambda a:utility[a].mean());alt=max([a for a in ARMS if a!='preserve'],key=lambda a:utility[a].mean())
  choices=[];policy_models=[]
  for kind in ['sparse','dense']:
   for alpha in [.1,1.,10.]:
    pred=oof(v,y,groups,kind,'policy',alt,alpha);selected=pred.argmax(axis=1);score=y[np.arange(len(y)),selected].mean();choices.append({'kind':kind,'alpha':alpha,'oof_mean':float(score),'mode':'policy'});policy_models.append((score,kind,alpha,pred))
  score,kind,alpha,pred=max(policy_models,key=lambda x:x[0]);policy=fit_reg(v,y,kind,'policy',alt,alpha)
  # Post-answer selector is restricted to TWO candidates, yielding seven generative calls.
  target=utility[alt]-utility['preserve'];candidates=[]
  for k in ['sparse','dense']:
   for a in [.1,1.,10.]:
    p=oof(v,target,groups,k,'candidate',alt,a)
    for threshold in [-.1,-.05,0.,.05,.1]:
     use=p>threshold;s=np.where(use,utility[alt],utility['preserve']).mean();candidates.append((s,k,a,threshold,p))
  cscore,ck,ca,ct,cp=max(candidates,key=lambda x:x[0]);candidate=fit_reg(v,target,ck,'candidate',alt,ca)
  # Early gate uses only question + direct draft. Its expensive route is a fixed adaptive solver.
  early_target=utility['adaptive']-utility['direct'];gates=[]
  full_mean=utility['adaptive'].mean();full_strict=j['adaptive'][:,0].mean()
  thresholds=[-.5,-.2,-.1,-.05,0.,.025,.05,.1,.2,.5]
  for k in ['sparse','dense']:
   for a in [.1,1.,10.]:
    p=oof(v,early_target,groups,k,'early',alt,a)
    for threshold in thresholds:
     route=p>threshold;u=np.where(route,utility['adaptive'],utility['direct']);strict=np.where(route,j['adaptive'][:,0],j['direct'][:,0])
     if u.mean()>=full_mean-.01 and strict.mean()>=full_strict-.01:gates.append((float((~route).mean()),float(u.mean()),k,a,threshold,p))
  if gates:
   skip,gscore,gk,ga,gt,gp=max(gates,key=lambda x:(x[0],x[1]));gate=fit_reg(v,early_target,gk,'early',alt,ga)
  else:
   skip=0.;gscore=full_mean;gk='dense';ga=1.;gt=-1e9;gate=fit_reg(v,early_target,gk,'early',alt,ga)
  record={'family':f,'development_questions':128,'candidate_alternative':alt,'best_fixed_on_development':bestfixed,'development_fixed_means':{a:float(utility[a].mean()) for a in ARMS},'policy':{'kind':kind,'alpha':alpha,'oof_mean':float(score),'candidates':choices},'candidate':{'kind':ck,'alpha':ca,'threshold':ct,'oof_mean':float(cscore),'generative_calls':7},'early':{'kind':gk,'alpha':ga,'threshold':gt,'oof_skip_fraction':float(skip),'oof_mean':float(gscore),'mean_tolerance':.01,'strict_tolerance':.01,'expensive_route':'adaptive','features':'question+draft ONLY'},'confirmation_labels_used':False,'full_benchmark_used':False,'development_id_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest()}
  path=EXP/'frozen'/f'{f}.joblib';joblib.dump({'policy':policy,'candidate':candidate,'early':gate,'record':record},path);record['model_sha256']=hashlib.sha256(path.read_bytes()).hexdigest();atomic(EXP/'frozen'/f'{f}.json',record);results[f]=record;print(json.dumps(record),flush=True)
 atomic(ready,{'status':'frozen before confirmation-label audit','families':FAMILIES,'models':results,'fit_seconds':time.perf_counter()-start})
if __name__=='__main__':main()
