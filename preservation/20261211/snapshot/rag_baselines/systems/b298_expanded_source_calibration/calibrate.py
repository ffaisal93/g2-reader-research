"""Choose only on clean train/dev calibration; report old CHECK diagnostically.

No coefficient fitting. This follows the six-candidate rule frozen before any
new quality grading. All four actors are observed: not an inference-cost win.
"""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
HERE=ROOT/'experiments/b298_expanded_source_calibration';HEADS=ROOT/'experiments/b297_expert_readout_repair';CRITIC=ROOT/'experiments/b292_trained_source_critic';ACTORS=ROOT/'experiments/b286_representative_training_actors';CONTROL=ROOT/'experiments/b288_full_reference_controls';FUSION=ROOT/'experiments/b294_matched_fusion_control'
ARMS=['joint','text','refined','fusion'];KEYS=['correct','factually_correct','complete'];NAMES=['affine_source','adapted_source','frozen_source']
def grade(folder,uid):
 v=json.loads((folder/(uid+'.json')).read_text())['judge'];return [int(v[k]) for k in KEYS]
def utility(p,reduction,available):return np.where(available,p.min(2) if reduction=='minimum' else p.mean(2),-np.inf)
def main():
 frozen=json.loads((HERE/'FROZEN.json').read_text());assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in frozen['weight_files'].items());metadata=read(HERE/'CLEAN_INCLUDED_METADATA.jsonl');assert all(r['dataset']=='spiqa_native_train' or (r['dataset']=='qasper_native' and r.get('public_split') in ['train','dev']) for r in metadata)
 split=json.loads((CRITIC/'CALIBRATION_SPLIT.json').read_text());am=json.loads((ACTORS/'teacher/MAP.json').read_text());rm=json.loads((CONTROL/'MAP.json').read_text());fm=json.loads((FUSION/'teacher/MAP.json').read_text());newmap=json.loads((HERE/'teacher/MAP.json').read_text());results={}
 for family in ['q3','q35','gemma4_e4b']:
  old=[r for r in read(HEADS/'inputs'/(family+'.jsonl')) if r['split']=='validation'];extra=read(HERE/'inputs'/(family+'.jsonl'));records=[];yy=[]
  for row in old:
   q=row['id'];yy.append([grade(ACTORS/'teacher/primary',am[family+'::'+a+'::'+q]) for a in ['joint','text']]+[grade(ACTORS/'teacher/primary',rm[family+'::'+q]),grade(FUSION/'teacher/primary',fm[family+'::'+q])])
  for row in extra:
   q=row['id'];p=HERE/'records'/family/(hashlib.sha256(q.encode()).hexdigest()+'.json');v=json.loads(p.read_text());assert v['complete'];assert v['feature_file_sha256']==hashlib.sha256(p.with_suffix('.npz').read_bytes()).hexdigest();records.append((v,p.with_suffix('.npz')));yy.append([grade(HERE/'teacher/primary',newmap[family+'::'+a+'::'+q]) for a in ARMS])
  y=np.array(yy);n=len(y);selection=np.array([r['id'] in split['selection_ids'] for r in old]+[True]*len(extra));check=~selection;rows=old+extra;available=np.array([[bool(r['answers'][a].strip()) for a in ARMS] for r in old]+[[bool(v['answers'][a].strip()) for a in ARMS] for v,p in records]);assert available.any(1).all();profiles={};states={}
  for name in NAMES:
   prior={r['id']:r for r in read(HEADS/'predictions'/family/(name+'.jsonl'))};values=[np.array([prior[r['id']]['probabilities'][a] for a in ARMS]) for r in old];head=torch.load(HEADS/'training'/family/(name+'_head.pt'),map_location='cpu',weights_only=True)
   for v,p in records:
    z=np.load(p);features=z['frozen' if name=='frozen_source' else 'adapted'];pr=torch.sigmoid(torch.nn.functional.linear(torch.tensor(features,dtype=head['weight'].dtype),head['weight'],head['bias'])).numpy();values.append(np.array([pr[v['arm_indices'][a]] for a in ARMS]))
   probs=np.array(values)
   for reduction in ['minimum','mean']:
    route=np.argmax(utility(probs,reduction,available),axis=1);value=y[np.arange(n),route];key=name+'/'+reduction;count=value[selection].sum(0).tolist();profiles[key]=dict(calibration_counts=count,old_selection_counts=value[:128][selection[:128]].sum(0).tolist(),extra_calibration_counts=value[128:].sum(0).tolist());states[key]=(route,value,probs)
  chosen=max(profiles,key=lambda k:(sum(profiles[k]['calibration_counts']),profiles[k]['calibration_counts'][0],k));route,value,probs=states[chosen];subsets={}
  native=np.array([r['curriculum']!='human_chart_train' for r in rows])
  for label,mask in [('calibration',selection),('calibration_native',selection&native),('calibration_chart',selection&~native),('old_check',check),('old_check_native',check&native),('old_check_chart',check&~native)]:
   count=value[mask].sum(0);controls={a:y[mask,i].sum(0).tolist() for i,a in enumerate(ARMS)};floor=np.max(np.array(list(controls.values())),axis=0);subsets[label]=dict(n=int(mask.sum()),selected=count.tolist(),controls=controls,meets_every_fixed_metric=bool(np.all(count>=floor)),routes=np.bincount(route[mask],minlength=4).tolist())
  name,reduction=chosen.split('/');parent=HEADS/'training'/family/(name+'_head.pt');atomic(HERE/'deployment'/(family+'.json'),dict(readout=name,reduction=reduction,head=str(parent),head_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),requires_source_adapter=name!='frozen_source',source_adapter=str(CRITIC/'training'/family/'adapter'),calibration_only_no_new_weight_fit=True,no_question_lookup=True,stopping_or_operator_order_not_yet_calibrated=True,not_a_deployment_cost_success=True))
  results[family]=dict(chosen=chosen,profiles=profiles,subsets=subsets,not_independent_confirmation=True)
 atomic(HERE/'RESULTS.json',dict(models=results,public_train_dev_only_selection=True,all_four_actors_observed_before_choice=True,no_cost_savings_claim=True,old_check_is_previously_inspected_development=True,no_main_table_change=True));print(json.dumps(results))
if __name__=='__main__':main()
