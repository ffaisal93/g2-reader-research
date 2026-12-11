"""Source-disjoint score correction, with an equal-sized own-FIT control.

The verifier is frozen. Fit twelve affine-logit parameters on80 questions it
never trained on; choose one stop threshold on54 other source-disjoint training
questions. No new LLM calls: fold the correction into its three-output head.
Identity and own-FIT80 corrections are controls, not selected using CHECK.
"""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
from systems.b311_all_expert_role_readouts.run import observations
from systems.b309_all_expert_source_critic.data import HERE as ROLE,ARMS
from systems.b314_end_to_end_source_exit.run import initial
HERE=ROOT/'experiments/b315_honest_score_correction';FIT=ROOT/'experiments/b296_actual_expert_training'
def group(r):return 'chart' if r['curriculum']=='human_chart_train' else r['stratum']
def own_ids():
 rows={f:read(ROLE/'data'/(f+'.jsonl')) for f in ['q3','q35','gemma4_e4b']};common=set.intersection(*[{r['id'] for r in rr} for rr in rows.values()]);want={'prose':45,'figure_or_table':21,'chart':14};out=[]
 for g,n in want.items():
  candidates=sorted([r['id'] for r in rows['q3'] if r['id'] in common and group(r)==g],key=lambda q:hashlib.sha256(('315-own-'+q).encode()).hexdigest());assert len(candidates)>=n;out+=candidates[:n]
 assert len(out)==80;return out

def main(family):
 split=json.loads((HERE/'SPLIT.json').read_text());assert json.loads((HERE/'SOURCE_AUDIT.json').read_text())[family]['overlap']==0;own=own_ids();p=HERE/'OWN_FIT_CONTROL_IDS.json'
 if p.exists():assert json.loads(p.read_text())['ids']==own
 else:atomic(p,dict(ids=own,matched_meta_fit_strata=True,no_outcome_based_sampling=True,common_to_all_three_critic_fit_sets=True))
 rows=observations(family);meta={r['id']:r for r in read(ROOT/'experiments/b297_expert_readout_repair/inputs'/(family+'.jsonl'))+read(ROOT/'experiments/b298_expanded_source_calibration/inputs'/(family+'.jsonl'))};head=torch.load(ROLE/'training'/family/'quality_head.pt',weights_only=True);w=head['weight'].double().numpy();b=head['bias'].double().numpy();h=np.array([r['source_features']['adapted'] for r in rows]);base_logits=h@w.T+b;y=np.array([r['quality'] for r in rows]);cal=np.array([r['id'] in split['threshold_calibration_ids'] for r in rows]);fit=np.array([r['id'] in split['meta_fit_ids'] for r in rows]);check=np.array([r['subset']=='check' for r in rows]);assert (int(fit.sum()),int(cal.sum()),int(check.sum()))==(80,54,64)
 pm=json.loads((FIT/'teacher/PRIMARY_MAP.json').read_text());ownrows={r['id']:r for r in read(ROLE/'data'/(family+'.jsonl'))};report={}
 for condition in ['identity','own_fit_control','honest']:
  export=dict(weight=torch.tensor(w,dtype=torch.float64),bias=torch.tensor(b,dtype=torch.float64));train=[]
  if condition!='identity':
   if condition=='honest':
    for i,r in enumerate(rows):
     if fit[i]:train.append(dict(id=r['id'],group=group(meta[r['id']]),answers=r['answers'],hidden=h[i],quality=y[i]))
   else:
    for q in own:
     r=ownrows[q];stem=hashlib.sha256(q.encode()).hexdigest();m=json.loads((ROLE/'features'/family/(stem+'.json')).read_text());fp=ROLE/'features'/family/(stem+'.npz');assert m['feature_file_sha256']==hashlib.sha256(fp.read_bytes()).hexdigest();z=np.load(fp)['adapted'];hh=np.array([z[m['arm_indices'][a]] for a in ARMS]);quality=[]
     for a in ARMS:
      v=json.loads((FIT/'teacher/primary'/(pm[family+'::'+a+'::'+q]+'.json')).read_text())['judge'];quality.append([int(v[k]) for k in ['correct','factually_correct','complete']])
     train.append(dict(id=q,group=group(r),answers=[r['answers'][a] for a in ARMS],hidden=hh,quality=np.array(quality)))
   assert len(train)==80;counts=Counter(r['group'] for r in train);xx=[];yy=[];weights=[]
   for r in train:
    seen={}
    for k,text in enumerate(r['answers']):
     if text in seen:assert np.array_equal(r['quality'][k],r['quality'][seen[text]]);continue
     seen[text]=k
    for k in seen.values():xx.append(r['hidden'][k]@w.T+b);yy.append(r['quality'][k]);weights.append(80/(3*counts[r['group']]*len(seen)))
   x=np.array(xx);target=np.array(yy);weights=np.array(weights);assert abs(weights.sum()-80)<1e-8;center=np.average(x,axis=0,weights=weights);scale=np.sqrt(np.average((x-center)**2,axis=0,weights=weights));assert np.all(scale>1e-6);co=[];bias=[]
   for k in range(3):
    assert len(np.unique(target[:,k]))==2;clf=LogisticRegression(C=1,solver='lbfgs',max_iter=1000,tol=1e-9,random_state=315);clf.fit((x-center)/scale,target[:,k],sample_weight=weights);assert clf.n_iter_[0]<1000;co.append(clf.coef_[0]/scale);bias.append(clf.intercept_[0]-(clf.coef_[0]/scale)@center)
   co=np.array(co);bias=np.array(bias);export=dict(weight=torch.tensor(co@w,dtype=torch.float64),bias=torch.tensor(bias+co@b,dtype=torch.float64));expected=base_logits@co.T+bias;actual=h@export['weight'].numpy().T+export['bias'].numpy();assert np.max(np.abs(expected-actual))<1e-8
  logits=h@export['weight'].numpy().T+export['bias'].numpy();prob=torch.sigmoid(torch.tensor(logits)).numpy();score=prob.mean(2);adequacy=prob.min(2);folder=HERE/'training'/family;folder.mkdir(parents=True,exist_ok=True);torch.save(export,folder/(condition+'_head.pt'));atomic(folder/(condition+'.json'),dict(critic_head_sha256=hashlib.sha256((ROLE/'training'/family/'quality_head.pt').read_bytes()).hexdigest(),correction_parameters=0 if condition=='identity' else 12,fit_contexts=len(train),fixed_C=1,targets='Existing unchanged reference-based primary S/F/C grades, not human-certified source truth.',equal_training_source_stratum_weight=True,source_disjoint_from_critic_fit=condition=='honest',no_extra_online_forward=True,fp64_folded_single_linear_head=True,training_ids=[r['id'] for r in train]))
  work=np.array([[r['work'][a] for a in ARMS] for r in rows]);search=np.array([r['work']['search'] for r in rows]);ref=work[:,0]+search+work[:,2];profiles=[];states={};idx=np.arange(len(rows));target=max(y[cal].sum(0).sum(1));thresholds=sorted(set([0.,1.000001]+[float(np.nextafter(float(v),np.inf)) for v in adequacy[cal,:2].ravel()]))
  for threshold in thresholds:
   route=[];expanded=[];queries=[]
   for i,r in enumerate(rows):
    choice,expand=initial(score[i,:2],adequacy[i,:2],r['answers'][:2],threshold);known=[0,1]
    if expand:
     known.append(2);available=[k for k in known if r['answers'][k].strip()];choice=max(available,key=lambda k:(score[i,k],-k)) if available else 0
    route.append(choice);expanded.append(expand);queries.append(len({r['answers'][k] for k in known if r['answers'][k].strip()}))
   route=np.array(route);expanded=np.array(expanded);value=y[idx,route];spent=work[:,0]+search+work[:,1]+expanded*work[:,2];count=value[cal].sum(0);qualifies=bool(count.sum()>=target and spent[cal].sum()<=ref[cal].sum());key=str(threshold);profiles.append(dict(key=key,threshold=threshold,counts=count.tolist(),qualifies=qualifies,generated_tokens=int(spent[cal].sum())));states[key]=(value,route,expanded,spent,np.array(queries))
  eligible=[v for v in profiles if v['qualifies']];chosen=max(eligible,key=lambda v:(sum(v['counts']),-v['generated_tokens'])) if eligible else None;summary={}
  if chosen:
   value,route,expanded,spent,queries=states[chosen['key']]
   groups=np.array([group(meta[r['id']]) for r in rows])
   for label,mask in [('threshold_calibration',cal),('development_check',check)]+[('check_'+g,check&(groups==g)) for g in ['prose','figure_or_table','chart']]:
    count=value[mask].sum(0);controls={a:y[mask,k].sum(0).tolist() for k,a in enumerate(ARMS)};summary[label]=dict(n=int(mask.sum()),counts=count.tolist(),controls=controls,avg3_floor=bool(count.sum()>=max(sum(v) for v in controls.values())),generated_tokens=int(spent[mask].sum()),reference_generated_tokens=int(ref[mask].sum()),expansions=int(expanded[mask].sum()),routes=np.bincount(route[mask],minlength=4).tolist(),generation_calls=int(3*mask.sum()+3*expanded[mask].sum()),cached_source_passes=int(queries[mask].sum()))
  # All-four ranking diagnosis is not the deployed cascade and spends all actors.
  u=score.copy()
  for i,r in enumerate(rows):
   for k in range(4):
    if not r['answers'][k].strip():u[i,k]=-np.inf
  all_choice=np.argmax(u,1);all_value=y[idx,all_choice];report[condition]=dict(chosen=chosen,summary=summary,all_four_diagnostic_check=all_value[check].sum(0).tolist(),profiles=profiles)
 atomic(HERE/'results'/(family+'.json'),dict(family=family,conditions=report,primary_condition='honest',no_condition_selection_using_check=True,token_proxy_not_actual_compute=True,no_success_claim=True,previously_inspected_check_is_development=True));print(json.dumps({family:{k:dict(chosen=v['chosen'],summary=v['summary'],all_four=v['all_four_diagnostic_check']) for k,v in report.items()}}),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);main(p.parse_args().family)
