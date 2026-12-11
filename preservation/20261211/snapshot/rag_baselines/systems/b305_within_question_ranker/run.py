"""Train a contextual difference ranker, not absolute cross-question confidence.

All valid within-question ordered pairs, including ties. Equal context weight,
fixed Ridge alpha1, zero intercept preserves antisymmetry. Three source outcome
differences have equal importance. Fit exclusively on234 eligible FIT questions.
Select adapted vs frozen representation on134 clean CAL, never CHECK.
"""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import Ridge
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
from systems.b304_bounded_portfolio.data import observations,ARMS
HERE=ROOT/'experiments/b305_within_question_ranker';DATA=ROOT/'experiments/b297_expert_readout_repair';OLD=ROOT/'experiments/b296_actual_expert_training';LABEL=ROOT/'experiments/b300_extractable_source_labels'
KEYS=['correct','factually_correct','complete']

def main():
 audit=json.loads((LABEL/'MERGE_AUDIT.json').read_text());assert audit['all_three_semantic_flags_must_agree_between_presentations'] and audit['old_valid_labels_never_overwritten'];sm=json.loads((OLD/'teacher/SOURCE_MAP.json').read_text());blocked=set(json.loads((OLD/'teacher/WITHHELD_QUESTIONS.json').read_text())['ids']);results={}
 for family in ['q3','q35','gemma4_e4b']:
  samples=[];manifests={};contexts=set()
  for r in read(DATA/'inputs'/(family+'.jsonl')):
   if r['split']!='fit' or r['id'] in blocked:continue
   stem=hashlib.sha256(r['id'].encode()).hexdigest();meta=json.loads((DATA/'features'/family/(stem+'.json')).read_text());fp=DATA/'features'/family/(stem+'.npz');assert meta['feature_file_sha256']==hashlib.sha256(fp.read_bytes()).hexdigest();z=np.load(fp);m=sm[family+'::'+r['id']];lp=LABEL/'merged_source'/(m['uid']+'.json');label=json.loads(lp.read_text());manifests[str(lp)]=hashlib.sha256(lp.read_bytes()).hexdigest();byid={v['id']:v for v in label['teacher']['candidates']};known={}
   for arm in ARMS:
    i=meta['arm_indices'][arm];cid=m['arms'][arm]
    if not meta['unique_answers'][i].strip():known[i]=np.zeros(3)
    elif cid and label['annotation_validity'].get(cid) and byid[cid].get('label_valid') is True:known[i]=np.array([int(byid[cid][k]) for k in KEYS])
   pairs=[(i,j) for i in known for j in known if i!=j]
   for i,j in pairs:samples.append(dict(id=r['id'],x={f:z[f][i].astype(np.float64)-z[f][j].astype(np.float64) for f in ['adapted','frozen']},y=known[i]-known[j],weight=1/len(pairs)))
   contexts.add(r['id'])
  assert len(contexts)==234
  rows=observations(family);cal=np.array([r['subset']!='check' for r in rows]);y=np.array([r['quality'] for r in rows]);profiles={};states={}
  for feature in ['adapted','frozen']:
   x=np.array([r['x'][feature] for r in samples]);target=np.array([r['y'] for r in samples]);scale=float(np.sqrt(np.mean(np.sum(x*x,1))));assert scale>0;weights=np.array([r['weight'] for r in samples]);weights*=len(contexts)/weights.sum()
   reg=Ridge(alpha=1.,fit_intercept=False,solver='cholesky');reg.fit(x/scale,target,sample_weight=weights);w=reg.coef_/scale;export=dict(weight=torch.tensor(w,dtype=torch.float64),bias=torch.zeros(3,dtype=torch.float64));folder=HERE/'training'/family;folder.mkdir(parents=True,exist_ok=True);torch.save(export,folder/(feature+'_head.pt'));atomic(folder/(feature+'.json'),dict(eligible_fit_contexts=234,fit_contexts=len({v['id'] for v in samples}),total_sample_weight=len(contexts),pairs=len(samples),fixed_alpha=1,antisymmetric_no_intercept=True,equal_context_weight=True,ties_retained=True,normalization_scale=scale,label_manifest_sha256=hashlib.sha256(json.dumps(manifests,sort_keys=True).encode()).hexdigest(),no_validation_fit=True))
   h=np.array([r['source_features'][feature] for r in rows]);u=np.mean(h@w.T,2)
   for i,r in enumerate(rows):
    for k in range(4):
     if not r['answers'][k].strip():u[i,k]=-np.inf
   route=np.argmax(u,1);value=y[np.arange(len(rows)),route];profiles[feature]=value[cal].sum(0).tolist();states[feature]=(route,value)
  chosen=max(profiles,key=lambda f:(sum(profiles[f]),profiles[f][0],f));route,value=states[chosen];summary={};native=np.array([r['native'] for r in rows])
  for name,mask in [('calibration',cal),('development_check',~cal),('check_native',~cal&native),('check_chart',~cal&~native)]:
   controls={arm:y[mask,k].sum(0).tolist() for k,arm in enumerate(ARMS)};count=value[mask].sum(0);summary[name]=dict(n=int(mask.sum()),counts=count.tolist(),controls=controls,quality_floor=bool(np.all(count>=np.max(np.array(list(controls.values())),0))),routes=np.bincount(route[mask],minlength=4).tolist())
  results[family]=dict(chosen=chosen,calibration_profiles=profiles,summary=summary)
 atomic(HERE/'RESULTS.json',dict(models=results,all_four_actors_observed=True,no_cost_win_claim=True,previously_inspected_check_is_development=True,no_benchmark_or_held_source_weight_fitting=True));print(json.dumps(results),flush=True)
if __name__=='__main__':main()
