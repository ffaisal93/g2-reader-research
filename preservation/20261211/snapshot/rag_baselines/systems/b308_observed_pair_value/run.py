"""Value of one additional route after observing J and T; no future inputs.

FIT-only Ridge(alpha1) predicts source-audited gain R/F over the *actual*
J/T incumbent chosen by the already frozen within-question ranker. Inputs are
only the two source states already computed to compare observed J and T.
One token price calibrated on134 clean CAL; CHECK never chooses parameters.
"""
import hashlib,json
import numpy as np
import torch
from sklearn.linear_model import Ridge
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
from systems.b304_bounded_portfolio.data import observations,fit_work,ARMS
from systems.b304_bounded_portfolio.run import act,breakpoints
HERE=ROOT/'experiments/b308_observed_pair_value';DATA=ROOT/'experiments/b297_expert_readout_repair';OLD=ROOT/'experiments/b296_actual_expert_training';LABEL=ROOT/'experiments/b300_extractable_source_labels';RANK=ROOT/'experiments/b305_within_question_ranker';KEYS=['correct','factually_correct','complete']
def main(option_value=False):
 global HERE
 if option_value:HERE=ROOT/'experiments/b310_option_value/observed_pair'
 assert json.loads((LABEL/'MERGE_AUDIT.json').read_text())['all_three_semantic_flags_must_agree_between_presentations'];sm=json.loads((OLD/'teacher/SOURCE_MAP.json').read_text());blocked=set(json.loads((OLD/'teacher/WITHHELD_QUESTIONS.json').read_text())['ids']);cfg=json.loads((RANK/'RESULTS.json').read_text())['models'];result={}
 for f in ['q3','q35','gemma4_e4b']:
  feature=cfg[f]['chosen'];head=torch.load(RANK/'training'/f/(feature+'_head.pt'),weights_only=True);rw=head['weight'].numpy();xx=[];yy=[];hashes={}
  for r in read(DATA/'inputs'/(f+'.jsonl')):
   if r['split']!='fit' or r['id'] in blocked:continue
   stem=hashlib.sha256(r['id'].encode()).hexdigest();meta=json.loads((DATA/'features'/f/(stem+'.json')).read_text());fp=DATA/'features'/f/(stem+'.npz');assert meta['feature_file_sha256']==hashlib.sha256(fp.read_bytes()).hexdigest();z=np.load(fp)[feature].astype(np.float64);states=np.array([z[meta['arm_indices'][a]] for a in ARMS]);score=(states@rw.T).mean(1);base=int(np.argmax(score[:2]));
   if not r['answers']['text'].strip():base=0
   xx.append(np.r_[states[0],states[1]]);m=sm[f+'::'+r['id']];lp=LABEL/'merged_source'/(m['uid']+'.json');v=json.loads(lp.read_text());hashes[str(lp)]=hashlib.sha256(lp.read_bytes()).hexdigest();byid={v['id']:v for v in v['teacher']['candidates']};values=[]
   for a in ARMS:
    cid=m['arms'][a]
    if not r['answers'][a].strip():values.append(0.)
    elif cid and v['annotation_validity'].get(cid) and byid[cid].get('label_valid') is True:values.append(float(np.mean([int(byid[cid][k]) for k in KEYS])))
    else:values.append(np.nan)
   yy.append([max(values[k]-values[base],0.) if option_value else values[k]-values[base] for k in [2,3]])
  assert len(xx)==234;x=np.array(xx);target=np.array(yy);center=x.mean(0);scale=float(np.sqrt(np.mean(np.sum((x-center)**2,1))));norm=(x-center)/scale;co=[];bias=[];stats={}
  for k,a in enumerate(['refined','fusion']):
   valid=np.isfinite(target[:,k]);assert valid.sum()>100;reg=Ridge(alpha=1.,solver='cholesky');reg.fit(norm[valid],target[valid,k]);co.append(reg.coef_/scale);bias.append(reg.intercept_-(reg.coef_/scale)@center);stats[a]=dict(valid_pairs=int(valid.sum()),positive=int((target[valid,k]>0).sum()),negative=int((target[valid,k]<0).sum()))
  co=np.array(co);bias=np.array(bias);folder=HERE/'training'/f;folder.mkdir(parents=True,exist_ok=True);torch.save(dict(weight=torch.tensor(co,dtype=torch.float64),bias=torch.tensor(bias,dtype=torch.float64)),folder/'gain_head.pt');atomic(folder/'CONFIG.json',dict(contexts=234,alpha=1,optimistic_option_value=option_value,perfect_rejection_assumption_not_a_safety_guarantee=option_value,feature=feature,only_observed_joint_and_text_source_states=True,no_refined_or_fusion_state_input=True,stats=stats,label_manifest_sha256=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),source_ranker_sha256=hashlib.sha256((RANK/'training'/f/(feature+'_head.pt')).read_bytes()).hexdigest()))
  rows=observations(f);cal=np.array([r['subset']!='check' for r in rows]);y=np.array([r['quality'] for r in rows]);h=np.array([r['source_features'][feature] for r in rows]);u=(h@rw.T).mean(2);base=np.argmax(u[:,:2],1);n=len(rows);ids=np.arange(n)
  for i,r in enumerate(rows):
   if not r['answers'][1].strip():base[i]=0
  gain=np.concatenate([h[:,0],h[:,1]],1)@co.T+bias;cost=fit_work(f)[1:];w=np.array([[r['work'][a] for a in ARMS] for r in rows]);search=np.array([r['work']['search'] for r in rows]);ref=w[:,0]+search+w[:,2];profiles=[];states={};quality_target=max(y[cal].sum(0).sum(1))
  for penalty in breakpoints(gain[cal],cost):
   action=act(gain,cost,penalty);route=base.copy();spent=w[:,0]+search+w[:,1];expanded=action>0
   for i,k in enumerate(action):
    if not k:continue
    arm=int(k+1);spent[i]+=w[i,arm]
    if rows[i]['answers'][arm].strip() and u[i,arm]>u[i,base[i]]:route[i]=arm
   value=y[ids,route];count=value[cal].sum(0);budget=bool(spent[cal].sum()<=ref[cal].sum());qualified=bool(count.sum()>=quality_target and budget);record=dict(penalty=penalty,counts=count.tolist(),avg3_floor=bool(count.sum()>=quality_target),token_budget=budget,qualifies=qualified,generated_tokens=int(spent[cal].sum()),actions=np.bincount(action[cal],minlength=3).tolist());profiles.append(record);states[penalty]=(route,value,action,spent)
  eligible=[v for v in profiles if v['qualifies']];chosen=max(eligible,key=lambda v:(sum(v['counts']),-v['generated_tokens'])) if eligible else None;summary={}
  if chosen:
   route,value,action,spent=states[chosen['penalty']];native=np.array([r['native'] for r in rows])
   for label,mask in [('calibration',cal),('development_check',~cal),('check_native',~cal&native),('check_chart',~cal&~native)]:
    count=value[mask].sum(0);controls={a:y[mask,k].sum(0).tolist() for k,a in enumerate(ARMS)};summary[label]=dict(n=int(mask.sum()),counts=count.tolist(),controls=controls,avg3_floor=bool(count.sum()>=max(sum(v) for v in controls.values())),every_metric_floor=bool(np.all(count>=np.max(np.array(list(controls.values())),0))),actions=np.bincount(action[mask],minlength=3).tolist(),routes=np.bincount(route[mask],minlength=4).tolist(),generated_tokens=int(spent[mask].sum()),reference_generated_tokens=int(ref[mask].sum()),generation_calls=int(3*mask.sum()+3*(action[mask]>0).sum()))
  result[f]=dict(chosen=chosen,summary=summary,profiles=profiles)
 atomic(HERE/'RESULTS.json',dict(models=result,token_proxy_not_actual_compute=True,all_costs_of_initial_J_SEARCH_T_included=True,no_success_claim=True,previously_inspected_check_is_development=True));print(json.dumps({f:dict(chosen=d['chosen'],summary=d['summary']) for f,d in result.items()}),flush=True)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--option-value',action='store_true');main(p.parse_args().option_value)
