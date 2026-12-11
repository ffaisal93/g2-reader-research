"""Six-route tree fitting on public FIT/CAL only; original policies stay frozen."""
import argparse
import numpy as np
from systems.b349_updated_refine_suite.common import *


def legacy_calibration(f):
 if f in ['q3','q35','gemma4_e4b']:
  p=ROOT/'experiments/b328_compiled_source_policy/frozen'/(f+'_policy.json')
  policy=json.loads(p.read_text())
  profile=policy.get('calibrated_profile')
  if profile is not None:return profile['counts'],str(p)
  p=ROOT/'experiments/b327_full_information_policy/DEVELOPMENT_RESULTS.json'
  return json.loads(p.read_text())['models'][f]['incumbent_cal_counts'],str(p)
 p=ROOT/'experiments/b339_complete_model_suite/frozen'/(f+'_policy.json');policy=json.loads(p.read_text())
 if policy['selected_index'] is not None:return policy['profiles'][policy['selected_index']]['counts'],str(p)
 p=ROOT/'experiments/b339_complete_model_suite/training'/f/'READOUT_CALIBRATION.json'
 return json.loads(p.read_text())['selected_threshold']['counts'],str(p)


def work_profile(actors,fit):
 def elapsed(stage):
  for k in ['generation_service_wall_seconds','wall_seconds','generation_gpu_seconds']:
   if k in stage:return float(stage[k])
  raise ValueError('Missing recorded stage timing')
 return {name:float(np.mean([elapsed(a['stages'][name]) for a,use in zip(actors,fit) if use])) for name in actors[0]['stages']}


def costs(work,expanded):
 plan=sum(work[k] for k in ['search','locate','ground'])
 fusion=sum(work[k] for k in ['fusion_visual','fusion_text','fusion'])
 root=work['direct']+work['text']+int(expanded)*(plan+work['dr_visual'])
 # V/T route calls are exactly the same draft calls already completed in C&R.
 extra=[0.,0.,0.,fusion,0. if expanded else plan+work['dr_visual'],
        work['text_ground']+work['dr_visual_text']+(0. if expanded else plan)]
 standalone=[root,work['direct'],work['text'],fusion,
             work['direct']+plan+work['dr_visual'],
             work['direct']+plan+work['text_ground']+work['dr_visual_text']]
 return root,np.asarray(extra),np.asarray(standalone)


def execution_cost(tree,x,root,extra,standalone,valid):
 node=tree;needs_check=False
 while 'action' not in node:
  j=node['feature'];needs_check |= j<37
  node=node['left'] if x[j]<=node['threshold'] else node['right']
 action=node['action'];needs_check |= action==0
 value=root+extra[action] if needs_check else standalone[action]
 if action and not valid[action] and not needs_check:value+=root
 return float(value)


def main(f):
 import torch
 from scipy.special import expit
 from systems.b138_state_aware_cascade.canonical import key
 from systems.b324_clean_global_options.postfit import observed_features
 from systems.b327_full_information_policy.run import tree_fit,tree_predict,PRICES
 config=json.loads(config_path(f).read_text());rows=inputs(f);fit=np.array([r['split']=='fit' for r in rows]);cal=~fit
 assert fit.sum()==234 and cal.sum()==134
 absolute=torch.load(config['absolute_head'],map_location='cpu',weights_only=True)
 ranking=torch.load(config['ranking_head'],map_location='cpu',weights_only=True)
 aw=absolute['weight'].numpy();ab=absolute['bias'].numpy();rw=ranking['weight'].numpy();rb=ranking['bias'].numpy()
 actors=[];observations=[];raw_labels=[]
 for row in rows:
  a=actor(row,f);actors.append(a)
  meta=json.loads((HERE/'features'/f/stem(row)).read_text());path=(HERE/'features'/f/stem(row)).with_suffix('.npz')
  assert meta['feature_sha256']==sha(path)
  assert meta['adapter_sha256']==config['adapter_sha256']
  assert all(meta['unique_answers'][meta['arm_indices'][arm]]==a['answers'][arm] for arm in ROLES)
  z=np.load(path)[config['feature']]
  h={arm:np.asarray(z[meta['arm_indices'][arm]],dtype=np.float64) for arm in ROLES}
  p={arm:expit(h[arm]@aw.T+ab) for arm in ROLES}
  rank={arm:float(np.mean(h[arm]@rw.T+rb)) for arm in ROLES}
  aliases={'joint':'visual','text':'text','refined':'dr_visual'}
  translated={k:a['answers'][v] for k,v in aliases.items()}
  choice,expanded,x=observed_features(row,translated,lambda arm:(p[aliases[arm]],rank[aliases[arm]]),lambda arm:h[aliases[arm]],config['threshold'])
  qualities={}
  for arm,body in a['answers'].items():
   if not body.strip():qualities[arm]=[0,0,0];continue
   label=json.loads((HERE/'teacher/primary'/(key(row['id'],body)+'.json')).read_text())['judge']
   assert all(type(label[k]) is bool for k in KEYS)
   qualities[arm]=[int(label[k]) for k in KEYS]
  base=qualities[aliases[choice]]
  options=['visual','text','fusion','dr_visual','dr_visual_text']
  original=a.get('original_answers',a['answers'])
  valid=[True]+[bool(original[arm].strip()) for arm in options]
  outcomes=[base]+[qualities[arm] if valid[j+1] else base for j,arm in enumerate(options)]
  observations.append(dict(id=row['id'],group=row['source_group_id'],split=row['split'],x=x.tolist(),expanded=expanded,base=base,outcomes=outcomes,valid=valid,selected=aliases[choice]))
  raw_labels.append(qualities)
 work=work_profile(actors,fit);x=np.asarray([o['x'] for o in observations]);base=np.asarray([o['base'] for o in observations]);quality=np.asarray([o['outcomes'] for o in observations]);gains=(quality-base[:,None,:]).mean(2)
 profiles_cost=[costs(work,o['expanded']) for o in observations]
 root=np.asarray([q[0] for q in profiles_cost]);extra=np.asarray([q[1] for q in profiles_cost]);standalone=np.asarray([q[2] for q in profiles_cost]);unit=float(extra[fit,1:].mean());assert unit>0
 fold=np.array([int(hashlib.sha256(('327-policy-fold::'+o['group']).encode()).hexdigest(),16)%5 for o in observations])
 old_counts,old_source=legacy_calibration(f)
 fixed_counts={arm:np.sum([q[arm] for q,use in zip(raw_labels,cal) if use],0).tolist() for arm in ['visual','text','fusion','dr_visual','dr_visual_text']}
 strict_floor=max(v[0] for v in fixed_counts.values());average_floor=max(sum(v) for v in fixed_counts.values());fusion_cost=sum(work[k] for k in ['fusion_visual','fusion_text','fusion'])
 trees=[];profiles=[]
 for price in PRICES:
  cv=[]
  if np.isfinite(price):
   utility=gains-price*extra/unit
   for depth in range(4):
    actions=np.full(len(rows),-1,dtype=int)
    for k in range(5):
     training=fit&(fold!=k);held=fit&(fold==k)
     assert not {o['group'] for o,use in zip(observations,training) if use}&{o['group'] for o,use in zip(observations,held) if use}
     tree=tree_fit(x[training],utility[training],depth);actions[held]=tree_predict(tree,x[held])
    cv.append(float(utility[np.where(fit)[0],actions[fit]].mean()))
   depth=max(range(4),key=lambda d:(cv[d],-d));tree=tree_fit(x[fit],utility[fit],depth)
  else:depth=0;tree=dict(action=0,count=int(fit.sum()))
  actions=tree_predict(tree,x);counts=quality[np.arange(len(rows)),actions][cal].sum(0)
  predicted=np.asarray([execution_cost(tree,xx,r,e,s,o['valid']) for xx,r,e,s,o in zip(x,root,extra,standalone,observations)])
  checks=dict(preserves_check_refine_each_metric=bool(np.all(counts>=base[cal].sum(0))),
      matches_best_fixed_strict=bool(counts[0]>=strict_floor),exceeds_best_fixed_avg3=bool(counts.sum()>average_floor),
      below_fusion_generation_work=bool(predicted[cal].sum()<fusion_cost*cal.sum()))
  trees.append(tree);profiles.append(dict(price=float(price) if np.isfinite(price) else None,depth=depth,counts=counts.tolist(),eligible=all(checks.values()),checks=checks,cv=cv,generation_work_proxy=float(predicted[cal].sum()),actions=np.bincount(actions[cal],minlength=6).tolist()))
 eligible=[i for i,p in enumerate(profiles) if p['eligible']]
 selected=max(eligible,key=lambda i:(sum(profiles[i]['counts']),-profiles[i]['generation_work_proxy'])) if eligible else None
 tree=trees[selected] if selected is not None else dict(action=0,count=int(fit.sum()))
 atomic(policy_path(f),dict(tree=tree,actions=ACTIONS,profiles=profiles,candidate_trees=trees,selected_index=selected,
  promoted_new_branch=selected is not None,candidate_fallback_is_updated_check_refine=True,
  calibration_recommends_retaining_legacy=selected is None,legacy_cal_counts=old_counts,legacy_cal_source=old_source,
  legacy_cal_source_sha256=sha(old_source),fit=234,cal=134,minimum_leaf=16,max_depth=3,split_quantiles=9,
  generation_proxy_excludes_checker=True,no_benchmark_inputs_or_outcomes_fitted=True))
 atomic(HERE/'data'/(f+'_POLICY_OBSERVATIONS.json'),observations)
 atomic(HERE/'frozen'/(f+'_POLICY_FROZEN.json'),dict(complete=True,policy_sha256=sha(policy_path(f)),source_config_sha256=sha(config_path(f)),no_benchmark_fitting=True,unix=time.time()))
 print(json.dumps(dict(family=f,selected=selected,tree=tree,legacy_cal_counts=old_counts)),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);main(p.parse_args().family)
