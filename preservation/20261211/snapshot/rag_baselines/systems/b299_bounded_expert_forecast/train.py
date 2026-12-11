"""FIT-only action-gain readouts from the observed joint-draft source state.

A full-information portfolio problem: actual T/R/F quality minus actual J
quality, equal Avg3, no hand reward weights. Predict using h(J,sources) only.
One alternative at most, then source-verify against J; no future-answer input
or online teacher. New runtime/policy calibration is separate.
"""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import Ridge
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
HERE=ROOT/'experiments/b299_bounded_expert_forecast';DATA=ROOT/'experiments/b297_expert_readout_repair';ACTUAL=ROOT/'experiments/b296_actual_expert_training'
ARMS=['text','refined','fusion'];METRICS=['correct','factually_correct','complete']

def main(output_root=None,source_labels=None,natural_states=None,export_dtype=torch.float32,optimistic_option=False):
 out=Path(output_root) if output_root is not None else HERE
 label_root=Path(source_labels) if source_labels is not None else ACTUAL/'teacher/source'
 if source_labels is not None:
  repair=json.loads((label_root.parent/'MERGE_AUDIT.json').read_text());assert repair['all_eight_preflights_passed'] and repair['old_valid_labels_never_overwritten']
 sm=json.loads((ACTUAL/'teacher/SOURCE_MAP.json').read_text());pm=json.loads((ACTUAL/'teacher/PRIMARY_MAP.json').read_text());blocked=set(json.loads((ACTUAL/'teacher/WITHHELD_QUESTIONS.json').read_text())['ids']);guard=json.loads((ACTUAL/'teacher/SOURCE_PREFLIGHT_RESULT.json').read_text());assert guard['passed']
 for family in ['q3','q35','gemma4_e4b']:
  rows=[r for r in read(DATA/'inputs'/(family+'.jsonl')) if r['split']=='fit' and r['id'] not in blocked];assert len(rows)==234;xx={k:[] for k in (['generation'] if natural_states is not None else ['adapted','frozen'])};labels={k:[] for k in ['source','primary']};hashes={}
  for r in rows:
   stem=hashlib.sha256(r['id'].encode()).hexdigest()
   if natural_states is None:
    p=DATA/'features'/family/(stem+'.json');meta=json.loads(p.read_text());assert meta['input_sha256']==hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest();fp=p.with_suffix('.npz');assert meta['feature_file_sha256']==hashlib.sha256(fp.read_bytes()).hexdigest();z=np.load(fp)
    # Only the joint proposal's source state is an input; no T/R/F features.
    j=meta['arm_indices']['joint']
    for feature in xx:xx[feature].append(z[feature][j].astype(np.float64))
   else:
    p=Path(natural_states)/'features'/family/(stem+'.json');meta=json.loads(p.read_text());fp=p.with_suffix('.npz');assert meta['joint_only_no_future_answer_input'] and meta['feature_file_sha256']==hashlib.sha256(fp.read_bytes()).hexdigest();xx['generation'].append(np.load(fp)['hidden'].astype(np.float64))
   m=sm[family+'::'+r['id']];sp=label_root/(m['uid']+'.json');v=json.loads(sp.read_text());hashes[str(sp)]=hashlib.sha256(sp.read_bytes()).hexdigest();byid={v['id']:v for v in v['teacher'].get('candidates',[]) if isinstance(v,dict) and 'id' in v};source={};primary={}
   for a in ['joint']+ARMS:
    cid=m['arms'][a]
    if not r['answers'][a].strip():source[a]=0.
    elif cid and v['annotation_validity'].get(cid) and byid.get(cid,{}).get('label_valid') is True:source[a]=float(np.mean([int(byid[cid][k]) for k in METRICS]))
    else:source[a]=None
    pp=ACTUAL/'teacher/primary'/(pm[family+'::'+a+'::'+r['id']]+'.json');pv=json.loads(pp.read_text())['judge'];primary[a]=float(np.mean([int(pv[k]) for k in METRICS]));hashes[str(pp)]=hashlib.sha256(pp.read_bytes()).hexdigest()
   for target,values in [('source',source),('primary',primary)]:
    labels[target].append([values[a]-values['joint'] if source['joint'] is not None and source[a] is not None else np.nan for a in ARMS])
  if optimistic_option:labels={k+'_option':np.maximum(np.asarray(v),0).tolist() for k,v in labels.items()}
  for feature,values in xx.items():
   raw=np.asarray(values);center=raw.mean(0);scale=float(np.sqrt(np.mean(np.sum((raw-center)**2,axis=1))));assert scale>0;x=(raw-center)/scale
   for target,yvalues in labels.items():
    y=np.asarray(yvalues);coefs=[];intercepts=[];stats={}
    for i,arm in enumerate(ARMS):
     valid=np.isfinite(y[:,i]);assert valid.sum()>=100;reg=Ridge(alpha=1.,solver='cholesky');reg.fit(x[valid],y[valid,i]);coefs.append(reg.coef_);intercepts.append(float(reg.intercept_));stats[arm]=dict(valid_pairs=int(valid.sum()),mean_gain=float(y[valid,i].mean()),positive=int((y[valid,i]>0).sum()),negative=int((y[valid,i]<0).sum()),tie=int((y[valid,i]==0).sum()))
    coef=np.asarray(coefs);intercept=np.asarray(intercepts);export=dict(weight=torch.tensor(coef/scale,dtype=export_dtype),bias=torch.tensor(intercept-(coef/scale)@center,dtype=export_dtype));expected=x@coef.T+intercept;actual=torch.nn.functional.linear(torch.tensor(raw,dtype=export_dtype),export['weight'],export['bias']).numpy();drift=float(np.max(np.abs(expected-actual)));assert drift<1e-5
    name=feature+'_'+target;folder=out/'training'/family;folder.mkdir(parents=True,exist_ok=True);torch.save(export,folder/(name+'.pt'));atomic(folder/(name+'.json'),dict(feature=feature,target=target,contexts=len(rows),arms=ARMS,alpha=1,dtype=str(export_dtype),normalization='FIT-centered; one scalar RMS vector norm, giving average squared vector norm1.',targets=('Positive part of observed alternative Avg3 minus observed J Avg3; optimistic option value assumes perfect rejection, NOT a safety guarantee.' if optimistic_option else 'Observed alternative Avg3 minus observed J Avg3; paired source-valid mask shared by both label controls.'),stats=stats,max_export_drift=drift,weight_sha256=hashlib.sha256((folder/(name+'.pt')).read_bytes()).hexdigest(),label_manifest_sha256=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),only_joint_state_is_an_input=True,no_future_answer_features=True,initial_verification_forward_required=feature!='generation',no_validation_weight_updates=True,no_online_teacher=True,primary_is_ablation_only=target.startswith('primary')))
  atomic(out/'training'/family/'COMPLETE.json',dict(fit_only=True,contexts=234,variants=[f+'_'+t for f in xx for t in labels]));print(json.dumps(dict(family=family,trained_gain_readouts=True)),flush=True)

if __name__=='__main__':main()
