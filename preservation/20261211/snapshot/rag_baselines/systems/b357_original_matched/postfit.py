"""Original source readouts/threshold and original five-route policy fitting."""
import numpy as np
from systems.b357_original_matched.common import *

def quality(row,body):
 from systems.b339_complete_model_suite.teacher import primary_key
 v=json.loads((HERE/'teacher/primary'/(primary_key(row,body)+'.json')).read_text())['judge']
 assert all(type(v[k]) is bool for k in KEYS)
 return [int(v[k]) for k in KEYS]

def load(category,actorcategory,row):
 a=json.loads((HERE/actorcategory/stem(row)).read_text());m=json.loads((HERE/category/stem(row)).read_text())
 path=(HERE/category/stem(row)).with_suffix('.npz');assert m['feature_sha256']==sha(path)
 assert m['actor_sha256']==sha(HERE/actorcategory/stem(row))
 assert all(m['unique_answers'][m['arm_indices'][arm]]==a['answers'][arm] for arm in CRITIC_ARMS)
 z=np.load(path)
 return a,{f:np.asarray([z[f][m['arm_indices'][arm]] for arm in CRITIC_ARMS],dtype=np.float64) for f in ['adapted','frozen']}

def main():
 import torch
 from scipy.special import expit
 from sklearn.linear_model import LogisticRegression,Ridge
 from systems.b324_clean_global_options.postfit import observed_features
 from systems.b327_full_information_policy.run import tree_fit,tree_predict,PRICES
 eligible=set(json.loads((BASE/'SPLITS.json').read_text())['fit']);calids=set(json.loads((BASE/'SPLITS.json').read_text())['cal'])
 supervised={r['id']:r for r in read(HERE/'data'/(FAMILY+'.jsonl'))};folder=HERE/'training'/FAMILY
 rr=critic_rows();actors=[];vectors={f:[] for f in ['adapted','frozen']}
 for row in rr:
  a,h=load('features','critic',row);actors.append(a)
  for f in vectors:vectors[f].append(h[f])
 vectors={f:np.asarray(h) for f,h in vectors.items()};cal=np.array([r['id'] in calids for r in rr]);assert cal.sum()==134
 labels=np.asarray([[quality(r,a['answers'][arm]) for arm in CRITIC_ARMS] if use else [[0,0,0]]*4 for r,a,use in zip(rr,actors,cal)])
 feature_profiles={};states={}
 for feature,h in vectors.items():
  sx=[];sy=[];sw=[];dx=[];dy=[];dw=[]
  for i,row in enumerate(rr):
   if row['id'] not in eligible:continue
   if row['id'] not in supervised:continue
   r=supervised[row['id']];enabled=[j for j,a in enumerate(CRITIC_ARMS) if r['supervision_enabled'][a]]
   for j in enabled:sx.append(h[i,j]);sy.append(r['quality'][CRITIC_ARMS[j]]);sw.append(1/len(enabled))
   pairs=[(j,k) for j in enabled for k in enabled if j!=k]
   for j,k in pairs:dx.append(h[i,j]-h[i,k]);dy.append(np.asarray(r['quality'][CRITIC_ARMS[j]])-r['quality'][CRITIC_ARMS[k]]);dw.append(1/len(pairs))
  x=np.asarray(sx);y=np.asarray(sy);center=x.mean(0);scale=float(np.sqrt(np.mean((x-center)**2)))
  assert scale>0 and len(dx)>100
  sample=np.asarray(sw);sample*=len(sample)/sample.sum();w=[];b=[]
  for j in range(3):
   lr=LogisticRegression(C=1,solver='lbfgs',max_iter=2000,tol=1e-8,random_state=297)
   lr.fit((x-center)/scale,y[:,j],sample_weight=sample);assert lr.n_iter_[0]<2000
   coef=lr.coef_[0]/scale;w.append(coef);b.append(float(lr.intercept_[0]-coef@center))
  w=np.asarray(w);b=np.asarray(b)
  torch.save(dict(weight=torch.tensor(w,dtype=torch.float64),bias=torch.tensor(b,dtype=torch.float64)),folder/(feature+'_source_head.pt'))
  dx=np.asarray(dx);dy=np.asarray(dy);norm=float(np.sqrt(np.mean(np.sum(dx*dx,1))))
  weights=np.asarray(dw);weights*=234/weights.sum() # Original B312 includes all eligible FIT contexts.
  reg=Ridge(alpha=1.,fit_intercept=False,solver='cholesky');reg.fit(dx/norm,dy,sample_weight=weights)
  rw=reg.coef_/norm
  torch.save(dict(weight=torch.tensor(rw,dtype=torch.float64),bias=torch.zeros(3,dtype=torch.float64)),folder/(feature+'_rank_head.pt'))
  probabilities=expit(h@w.T+b);ranks=(h@rw.T).mean(2);selection=ranks.copy()
  for i,a in enumerate(actors):
   for j,arm in enumerate(CRITIC_ARMS):
    if not a['answers'][arm].strip():selection[i,j]=-np.inf
  choices=selection.argmax(1);counts=labels[np.arange(len(rr)),choices][cal].sum(0)
  feature_profiles[feature]=counts.tolist();states[feature]=(probabilities,ranks)
 feature=max(feature_profiles,key=lambda f:(sum(feature_profiles[f]),feature_profiles[f][0],f))
 p,rank=states[feature];base=rank[:,:2].argmax(1)
 for i,a in enumerate(actors):
  if not a['answers']['text'].strip() or a['answers']['text']==a['answers']['joint']:base[i]=0
 gap=p[np.arange(len(rr)),base].min(1)
 later=rank.copy()
 for i,a in enumerate(actors):
  for j,arm in enumerate(CRITIC_ARMS):
   if not a['answers'][arm].strip():later[i,j]=-np.inf
 after=later[:,:3].argmax(1)
 # Exact original B313 uses token budget for source-threshold calibration.
 work=np.array([[a['stages']['joint']['output_tokens'],a['stages']['text']['output_tokens'],
  sum(a['stages'][k]['output_tokens'] for k in ['locate','ground','refined'])] for a in actors])
 search=np.array([a['stages']['search']['output_tokens'] for a in actors]);reference=work[:,0]+search+work[:,2]
 thresholds=sorted(set([0.,float(gap[cal].max()+1)]+[float(np.nextafter(v,np.inf)) for v in gap[cal]]))
 target=max(labels[cal].sum(0).sum(1));profiles=[]
 for threshold in thresholds:
  expanded=gap<threshold;choice=np.where(expanded,after,base);count=labels[np.arange(len(rr)),choice][cal].sum(0)
  spent=work[:,0]+search+work[:,1]+expanded*work[:,2]
  profiles.append(dict(threshold=threshold,counts=count.tolist(),expansions=int(expanded[cal].sum()),
   generated_tokens=int(spent[cal].sum()),avg3_floor=bool(count.sum()>=target),
   token_budget=bool(spent[cal].sum()<=reference[cal].sum()),qualifies=bool(count.sum()>=target and spent[cal].sum()<=reference[cal].sum())))
 allowed=[v for v in profiles if v['qualifies']]
 chosen=max(allowed,key=lambda v:(sum(v['counts']),-v['generated_tokens'])) if allowed else None
 atomic(HERE/'SOURCE_CALIBRATION.json',dict(feature=feature,feature_profiles=feature_profiles,chosen=chosen,profiles=profiles,
  fit_eligible=234,fit_supervised=len(supervised),cal=134,rank_normalization_contexts=234,
  original_B312_and_B313_selection=True))
 if chosen is None:
  atomic(HERE/'NO_SOURCE_POLICY.json',dict(complete=True,reason='Original B313 has no qualifying threshold; no later zero-threshold fallback is substituted',no_benchmark_scoring=True))
  return
 config=dict(family=FAMILY,feature=feature,threshold=chosen['threshold'],adapter=str(folder/'adapter'),
  adapter_sha256=sha(folder/'adapter/adapter_model.safetensors'),absolute_head=str(folder/(feature+'_source_head.pt')),
  absolute_sha256=sha(folder/(feature+'_source_head.pt')),ranking_head=str(folder/(feature+'_rank_head.pt')),
  ranking_sha256=sha(folder/(feature+'_rank_head.pt')),original_schema=True)
 atomic(config_path(),config)
 rr=policy_rows();fit=np.array([r['split']=='fit' for r in rr]);cal=~fit;obs=[];actors=[]
 for row in rr:
  a,h=load('policy_features','policy',row);actors.append(a);h=h[feature]
  probs=expit(h@np.asarray(torch.load(config['absolute_head'],weights_only=True)['weight']).T+np.asarray(torch.load(config['absolute_head'],weights_only=True)['bias']))
  rankhead=torch.load(config['ranking_head'],weights_only=True);rank=(h@rankhead['weight'].numpy().T).mean(1)
  index={arm:j for j,arm in enumerate(CRITIC_ARMS)}
  choice,expanded,x=observed_features(row,a['answers'],lambda arm:(probs[index[arm]],rank[index[arm]]),lambda arm:h[index[arm]],config['threshold'])
  y={arm:np.asarray(quality(row,a['answers'][arm])) for arm in POLICY_ARMS}
  obs.append(dict(id=row['id'],group=row['source_group_id'],split=row['split'],x=x.tolist(),expanded=expanded,
   base=y[choice].tolist(),quality={arm:v.tolist() for arm,v in y.items()},valid={arm:bool(a['answers'][arm].strip()) for arm in POLICY_ARMS}))
 # Exact original B324/B327 measured-cost field, not B339 HTTP wall seconds.
 times={name:float(np.mean([a['stages'][name]['generation_gpu_seconds'] for a,use in zip(actors,fit) if use])) for name in actors[0]['stages']}
 plan=sum(times[k] for k in ['search','locate','ground']);fusion=sum(times[k] for k in ['fusion_visual','fusion_text','fusion'])
 costs=np.array([[0.,times['fusion_visual'],fusion,
  times['direct']+times['dr_visual']+(0. if o['expanded'] else plan),
  times['direct']+times['text_ground']+times['dr_visual_text']+(0. if o['expanded'] else plan)] for o in obs])
 unit=costs[fit,1:].mean();root=np.array([times['joint']+times['text']+(plan+times['refined'] if o['expanded'] else 0.) for o in obs])
 x=np.array([o['x'] for o in obs]);base=np.array([o['base'] for o in obs])
 outcome=np.array([[(o['quality'][arm] if o['valid'][arm] else o['base']) for arm in OPTIONS] for o in obs])
 gains=np.c_[np.zeros(len(rr)),(outcome-base[:,None,:]).mean(2)]
 fold=np.array([int(hashlib.sha256(('327-policy-fold::'+o['group']).encode()).hexdigest(),16)%5 for o in obs])
 fixed={arm:np.sum([o['quality'][arm] for o,use in zip(obs,cal) if use],axis=0).tolist() for arm in POLICY_ARMS}
 strict=max(v[0] for v in fixed.values());average=max(sum(v) for v in fixed.values());trees=[];profiles=[]
 for price in PRICES:
  cv=[]
  if np.isfinite(price):
   utility=gains-price*costs/unit
   for depth in range(4):
    actions=np.full(len(rr),-1,dtype=int)
    for k in range(5):
     training=fit&(fold!=k);held=fit&(fold==k)
     assert not {o['group'] for o,use in zip(obs,training) if use}&{o['group'] for o,use in zip(obs,held) if use}
     t=tree_fit(x[training],utility[training],depth);actions[held]=tree_predict(t,x[held])
    cv.append(float(utility[np.where(fit)[0],actions[fit]].mean()))
   depth=max(range(4),key=lambda d:(cv[d],-d));t=tree_fit(x[fit],utility[fit],depth)
  else:depth=0;t=dict(action=0,count=234)
  actions=tree_predict(t,x);values=base.copy();called=actions>0;values[called]=outcome[np.where(called)[0],actions[called]-1]
  count=values[cal].sum(0);proxy=root+costs[np.arange(len(rr)),actions]
  checks=dict(preserve_keep_each_metric=bool(np.all(count>=base[cal].sum(0))),match_best_fixed_strict=bool(count[0]>=strict),
   exceed_best_fixed_avg3=bool(count.sum()>average),generation_GPU_proxy_below_fusion=bool(proxy[cal].sum()<fusion*cal.sum()))
  trees.append(t);profiles.append(dict(price=float(price) if np.isfinite(price) else None,depth=depth,counts=count.tolist(),checks=checks,
   eligible=all(checks.values()),cv=cv,predicted_total_generation_work=float(proxy[cal].sum()),actions=np.bincount(actions[cal],minlength=5).tolist()))
 eligible=[i for i,p in enumerate(profiles) if p['eligible']]
 selected=max(eligible,key=lambda i:(sum(profiles[i]['counts']),-profiles[i]['predicted_total_generation_work'])) if eligible else None
 tree=trees[selected] if selected is not None else dict(action=0,count=234)
 atomic(policy_path(),dict(tree=tree,actions=['keep']+OPTIONS,selected_index=selected,profiles=profiles,candidate_trees=trees,
  fit=234,cal=134,features=41,cost_field='generation_gpu_seconds',original_B327=True,no_legacy_adaptive_floor=True))
 atomic(HERE/'POLICY_OBSERVATIONS.json',obs)
 atomic(HERE/'FROZEN.json',dict(config_sha256=sha(config_path()),policy_sha256=sha(policy_path()),source_recipe_matched=True,
  policy_recipe_matched=True,no_benchmark_fitting=True,unix=time.time()))
 print(json.dumps(dict(family=FAMILY,source_threshold=chosen['threshold'],feature=feature,tree=tree)),flush=True)
