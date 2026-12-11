"""Choose a default from validation, not from a hard-coded backbone rule."""
import hashlib,json,re
from pathlib import Path
import joblib
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from systems.b256_graph_evidence_probe.train import fit,predict,cutoff
from systems.b156_native_source_clean_policy.native import read,atomic
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');HERE=ROOT/'experiments/b258_symmetric_adaptive_default';FEATURES=ROOT/'experiments/b256_graph_evidence_probe';BANK=ROOT/'experiments/b194_joint_reuse_value'

def coverage(q,a):
 words=lambda s:set(re.findall(r'[a-z][a-z0-9_]+',s.lower()))-ENGLISH_STOP_WORDS;numbers=lambda s:set(re.findall(r'\b\d+(?:[.,]\d+)*\b',s));qw,aw=words(q),words(a);qn,an=numbers(q),numbers(a);low=q.lower()
 return np.asarray([len(qw),len(aw),len(qw&aw)/max(1,len(qw)),len(qn),len(qn&an)/max(1,len(qn)),len(an),*[(len(re.findall(r'\b'+w+r'\b',low))) for w in ['what','which','why','how','when','who','and','both','all','each','between','compare','difference','are','were']],len(re.findall(r'(?:^|\n)\s*(?:[-*]|\d+[.)])\s',a)),len(a.split()),float(bool(re.search(r'\b(because|due to|therefore|since|so that)\b',a,re.I)))],dtype=float)

def main():
 protocol=dict(hypothesis='An always-refine default is inappropriate when the direct expert is better. Select the default from the same training-validation procedure for every backbone, then learn cost-aware safe switches.',default_rule='Higher average of strict/factual/complete on the selection half of CAL; ties cheaper joint. No backbone-name rule.',switch_labels='Cheaper alternative admissible if no worse in every metric. More expensive alternative admissible only if no worse in every metric and strictly better in at least one.',inputs='Native current-answer confidence/retrieval statistics, general question/draft coverage counts, optional frozen entailment features. No gold/future answer or source IDs.',training='512 FIT questions/model; paper-grouped5fold OOF chooses feature view and C by safe admissible-switch coverage, tie logloss then smaller C.',threshold='One CAL half fixes a zero-inadmissible-switch confidence cutoff; other source-disjoint half is a diagnostic check. No retuning after that check.',calibration_has_been_used_in_prior_development=True,untouched_confirmation_required=True,formal_guarantee=False,implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());atomic(HERE/'PROTOCOL.json',protocol);out={}
 for family in ['q3','q35']:
  rows={r['id']:r for r in read(ROOT/'experiments/b251_visual_value_critic/data'/(family+'.jsonl'))};data={}
  for split,n in [('fit',512),('calibration',128)]:
   paths=sorted((FEATURES/'features'/split/family).glob('*.json'));assert len(paths)==n;rs=[json.loads(p.read_text()) for p in paths];native=[];ev=[];g=[];groups=[]
   for p,r in zip(paths,rs):
    row=rows[r['id']]
    with np.load((BANK/'states'/split/family/p.name).with_suffix('.npz')) as z:native.append(np.r_[z['uncertainty'],z['metadata'],coverage(row['question'],row['draft'])])
    ev.append(r['measurement']['features']);g.append([row['grades']['joint'],row['grades']['full']]);groups.append(row['source_group_id'])
   data[split]=dict(records=rs,native=np.asarray(native),evidence=np.c_[native,ev],grade=np.asarray(g),groups=groups,eligible=np.asarray([bool(rows[r['id']]['draft'].strip()) for r in rs]))
  tr,cal=data['fit'],data['calibration'];select,check=next(iter(GroupKFold(2).split(np.arange(128),groups=cal['groups'])));means=cal['grade'][select].mean((0,2));default=int(means[1]>means[0]);other=1-default;strict=other>default;models={};profiles={}
  for base in [0,1]:
   alt=1-base;change=tr['grade'][:,alt]-tr['grade'][:,base];admissible=(change>=0).all(1)&((change>0).any(1) if alt>base else True);folds=list(GroupKFold(5).split(np.arange(512),groups=tr['groups']));trials=[]
   for kind in ['native','evidence']:
    for c in [.01,.1,1.]:
     p=np.zeros(512)
     for a,b in folds:p[b]=predict(fit(tr[kind][a],admissible[a],c),tr[kind][b])
     tau=cutoff(1-p,~admissible,tr['eligible']);safe=tr['eligible']&((1-p)<tau);trials.append(dict(kind=kind,C=c,fit_safe_switches=int(safe.sum()),fit_logloss=float(log_loss(admissible,p))))
   best=max(trials,key=lambda r:(r['fit_safe_switches'],-r['fit_logloss'],-r['C']));bundle=fit(tr[best['kind']],admissible,best['C']);prob=predict(bundle,cal[best['kind']]);delta=cal['grade'][:,alt]-cal['grade'][:,base];valid=(delta>=0).all(1)&((delta>0).any(1) if alt>base else True);tau=cutoff(1-prob[select],~valid[select],cal['eligible'][select]);switch=cal['eligible']&((1-prob)<tau);chosen=np.where(switch[:,None],cal['grade'][:,alt],cal['grade'][:,base]);harm=((chosen[check]-cal['grade'][check,base])<0).any(1);floor=bool((chosen[check].sum(0)>=cal['grade'][check].sum(0).max(0)-.01*len(check)).all());gain=int((chosen[check]-cal['grade'][check,base]).sum());nontrivial=bool(switch[check].any() and (gain>0 if alt>base else gain>=0));profile=dict(base=['joint','full'][base],alternative=['joint','full'][alt],selected=best,trials=trials,threshold=tau,selection_switches=int(switch[select].sum()),check_switches=int(switch[check].sum()),check_harms=int(harm.sum()),check_quality=(100*chosen[check].mean(0)).tolist(),check_base_quality=(100*cal['grade'][check,base].mean(0)).tolist(),check_strongest_fixed_floor=floor,full_calibration_quality=(100*chosen.mean(0)).tolist(),full_calibration_switches=int(switch.sum()),nontrivial_check_gain=gain,promising=not harm.any() and floor and nontrivial);profiles[str(base)]=profile;models[str(base)]=bundle
  selected=profiles[str(default)];folder=HERE/'heads'/family;folder.mkdir(parents=True,exist_ok=True);joblib.dump(models[str(default)],folder/'policy.joblib');out[family]=dict(selection_fixed_mean_percent=(100*means).tolist(),default=['joint','full'][default],selected_profile=selected,other_direction_diagnostic_only=profiles[str(other)],selected_direction_not_changed_after_check=True,check_cases=len(check),selection_cases=len(select));atomic(folder/'CONFIG.json',dict(family=family,default=selected['base'],alternative=selected['alternative'],kind=selected['selected']['kind'],threshold=selected['threshold'],head=str(folder/'policy.joblib'),head_sha256=hashlib.sha256((folder/'policy.joblib').read_bytes()).hexdigest(),selection_ids=[cal['records'][i]['id'] for i in select],check_ids=[cal['records'][i]['id'] for i in check]))
 atomic(HERE/'RESULTS.json',dict(families=out,common_method_promising=all(v['selected_profile']['promising'] for v in out.values()),development_only=True,no_actual_serving_cost_yet=True,no_untouched_evaluation_claim=True))
if __name__=='__main__':main()
