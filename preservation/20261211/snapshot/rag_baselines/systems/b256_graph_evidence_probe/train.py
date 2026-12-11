"""Proper continuation-risk learning; no benefits allowed to cancel harms."""
import hashlib,json
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss,roc_auc_score
from systems.b256_graph_evidence_probe.run import HERE,ROOT,BANK
from systems.b156_native_source_clean_policy.native import read,atomic

def fit(x,y,c):
 scale=StandardScaler().fit(x);model=LogisticRegression(C=c,max_iter=1000,solver='liblinear',random_state=256).fit(scale.transform(x),y);return dict(scale=scale,model=model)
def predict(b,x):return b['model'].predict_proba(b['scale'].transform(x))[:,1]
def cutoff(scores,harm,eligible):
 chosen=[]
 for value in np.unique(scores[eligible]):
  accepted=eligible&(scores<=value)
  if (accepted&harm).any():break
  chosen.append(float(value))
 if not chosen:return float(-1.)
 last=chosen[-1];later=scores[eligible&(scores>last)];return float((last+later.min())/2) if len(later) else float(2.)
def main():
 out={}
 for family in ['q3','q35']:
  rows={r['id']:r for r in read(ROOT/'experiments/b251_visual_value_critic/data'/(family+'.jsonl'))};loaded={}
  for split,n in [('fit',512),('calibration',128)]:
   paths=sorted((HERE/'features'/split/family).glob('*.json'));assert len(paths)==n;records=[json.loads(p.read_text()) for p in paths];native=[];evidence=[]
   for p,r in zip(paths,records):
    with np.load((BANK/'states'/split/family/p.name).with_suffix('.npz')) as z:native.append(np.r_[z['uncertainty'],z['metadata']])
    evidence.append(r['measurement']['features'])
   grade=np.asarray([[rows[r['id']]['grades'][k] for k in ['joint','full']] for r in records]);groups=[rows[r['id']]['source_group_id'] for r in records];eligible=np.asarray([bool(rows[r['id']]['draft'].strip()) for r in records]);loaded[split]=dict(records=records,groups=groups,grades=grade,eligible=eligible,native=np.asarray(native),evidence=np.c_[native,evidence])
  tr=loaded['fit'];cal=loaded['calibration'];harm=(tr['grades'][:,1]>tr['grades'][:,0]).any(1);folds=list(GroupKFold(5).split(np.arange(512),groups=tr['groups']));trials=[]
  for kind in ['native','evidence']:
   for c in [.01,.1,1.]:
    score=np.zeros(512)
    for a,b in folds:score[b]=predict(fit(tr[kind][a],harm[a],c),tr[kind][b])
    tau=cutoff(score,harm,tr['eligible']);accept=tr['eligible']&(score<tau);trials.append(dict(kind=kind,C=c,fit_oof_safe_exits=int(accept.sum()),fit_oof_auc=float(roc_auc_score(harm,score)),fit_oof_logloss=float(log_loss(harm,score))))
  best=max(trials,key=lambda r:(r['fit_oof_safe_exits'],-r['fit_oof_logloss'],-r['C']));bundle=fit(tr[best['kind']],harm,best['C']);score=predict(bundle,cal[best['kind']]);g=cal['grades'];bad=(g[:,1]>g[:,0]).any(1);first,check=next(iter(GroupKFold(2).split(np.arange(128),groups=cal['groups'])));tau=cutoff(score[first],bad[first],cal['eligible'][first]);accept=cal['eligible']&(score<tau);value=np.where(accept[:,None],g[:,0],g[:,1]);check_grade=value[check];j=g[check,0];r=g[check,1];check_zero_harm=not bool((accept[check]&bad[check]).any());check_floor=bool((check_grade.sum(0)>=np.maximum(j.sum(0),r.sum(0))-.01*len(check)).all())
  folder=HERE/'heads'/family;folder.mkdir(parents=True,exist_ok=True);joblib.dump(bundle,folder/'risk.joblib');config=dict(family=family,kind=best['kind'],threshold=tau,comparison='Exit to unchanged draft iff estimated continuation-repair probability is below threshold. Empty drafts continue.',online_teacher=False,selected_on_FIT_group_OOF=True,calibration_selection_ids=[cal['records'][i]['id'] for i in first],calibration_check_ids=[cal['records'][i]['id'] for i in check],no_source_group_overlap_between_cal_halves=True,head_path=str(folder/'risk.joblib'),head_sha256=hashlib.sha256((folder/'risk.joblib').read_bytes()).hexdigest());atomic(folder/'CONFIG.json',config)
  out[family]=dict(selected=best,trials=trials,calibration_selection_cases=len(first),calibration_check_cases=len(check),check_exits=int(accept[check].sum()),check_harms=int((accept[check]&bad[check]).sum()),check_zero_harm=check_zero_harm,check_strongest_fixed_metric_floor=check_floor,check_quality_percent=(100*check_grade.mean(0)).tolist(),check_joint_percent=(100*j.mean(0)).tolist(),check_reference_percent=(100*r.mean(0)).tolist(),full_calibration_quality_percent=(100*value.mean(0)).tolist(),full_calibration_exits=int(accept.sum()),full_calibration_harms=int((accept&bad).sum()),threshold=tau,promising_for_frozen_serving=check_zero_harm and check_floor and int(accept[check].sum())>0,formal_distribution_free_guarantee_claimed=False)
 atomic(HERE/'RISK_SCREEN.json',dict(families=out,calibration_only=True,confirmation_not_loaded=True,actual_cost_not_yet_verified=True,selection_rule='FIT paper-grouped OOF maximum zero-harm exit coverage, tie lower proper logloss and smaller C. Threshold from one source-group-disjoint CAL half, then fixed check on other half. Individual harms cannot be offset by aggregate repairs. No threshold retuning after check.'))
if __name__=='__main__':main()
