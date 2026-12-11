"""Learn SOLVE's incremental value from observed grounded information."""
import hashlib,json
from pathlib import Path
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import GroupKFold
from systems.b259_post_ground_value.features import HERE,ROOT,BANK
from systems.b156_native_source_clean_policy.native import read,atomic

def fit(x,y,cfg):
 scale=StandardScaler().fit(x);z=scale.transform(x)
 if cfg['learner']=='ridge':model=Ridge(alpha=cfg['alpha']).fit(z,y)
 else:model=MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=7,max_depth=2,min_samples_leaf=24,l2_regularization=10.,learning_rate=.05,early_stopping=False,random_state=259)).fit(z,y)
 return dict(scale=scale,model=model)
def predict(b,x):return b['model'].predict(b['scale'].transform(x))
def policy(score,j,r,solver,check,indices):
 unique=np.unique(score[indices]);thresholds=np.r_[-1e30,(unique[:-1]+unique[1:])/2,1e30];options=[]
 for tau in thresholds:
  use=score>tau;v=np.where(use[:,None],r,j);selected=v[indices];floor=np.maximum(j[indices].sum(0),r[indices].sum(0))-.01*len(indices);quality=bool((selected.sum(0)>=floor).all() and selected.sum()>=max(j[indices].sum(),r[indices].sum()));net=float((solver[indices]*(~use[indices])-check[indices]).sum())
  if quality and net>0:options.append(dict(threshold=float(tau),sum_three=int(selected.sum()),forecast_net_gpu_seconds=net,solve_cases=int(use[indices].sum())))
 return max(options,key=lambda x:(x['sum_three'],x['forecast_net_gpu_seconds'],-x['solve_cases'])) if options else None
def main():
 atomic(HERE/'HEAD_PROTOCOL.json',dict(target='Three signed primary-metric SOLVE-minus-draft outcomes.',fit_selection='Paper-grouped5fold OOF: maximum avg3 with per-metric floor against both constants and forecast net GPU saving; tie lower MSE.',learners='Ridge alpha1/10/100; shallow histogram boosting. Same grids both backbones.',features='Native same-pass statistics plus observed grounding coverage; optional pretrained support/entailment of grounding against actual text and draft.',calibration='First source-group-disjoint CAL half fixes one threshold; second half checks it without retuning.',cost='Forecast only; actual warmed paired servicing and all classifier work required before deployment.',zero_case_harm_is_not_required=True,per_metric_losses_cannot_be_hidden_by_composite=True,reused_development_pool_not_untouched=True,implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
 out={}
 for fam in ['q3','q35']:
  raw={r['id']:r for r in read(ROOT/'experiments/b251_visual_value_critic/data'/(fam+'.jsonl'))};datasets={}
  for split,n in [('fit',512),('calibration',128)]:
   paths=sorted((HERE/'features'/split/fam).glob('*.json'));assert len(paths)==n;records=[json.loads(p.read_text()) for p in paths];cheap=[];evidence=[];solo=[];solves=[];checks=[];grade=[];groups=[]
   for p,r in zip(paths,records):
    m=r['measurement'];row=raw[r['id']]
    with np.load((BANK/'states'/split/fam/p.name).with_suffix('.npz')) as z:cheap.append(np.r_[z['uncertainty'],z['metadata'],m['cheap']])
    evidence.append(np.r_[cheap[-1],m['evidence']]);solo.append(np.r_[m['cheap'],m['evidence']]);state=json.loads((BANK/'states'/split/fam/p.name).read_text());solves.append(state['stages']['solve']['generation_gpu_seconds']);checks.append(m['gpu_seconds']);grade.append([row['grades']['joint'],row['grades']['full']]);groups.append(row['source_group_id'])
   datasets[split]=dict(records=records,groups=groups,cheap=np.asarray(cheap),evidence=np.asarray(evidence),evidence_only=np.asarray(solo),solver=np.asarray(solves),check=np.asarray(checks),grade=np.asarray(grade))
  tr,cal=datasets['fit'],datasets['calibration'];y=tr['grade'][:,1]-tr['grade'][:,0];folds=list(GroupKFold(5).split(np.arange(512),groups=tr['groups']));trials=[]
  for kind in ['cheap','evidence','evidence_only']:
   for cfg in [dict(learner='ridge',alpha=a) for a in [1.,10.,100.]]+[dict(learner='boost',alpha=None)]:
    prediction=np.zeros(y.shape,float)
    for a,b in folds:prediction[b]=predict(fit(tr[kind][a],y[a],cfg),tr[kind][b])
    checks=np.zeros(512) if kind=='cheap' else tr['check'];candidate=policy(prediction.mean(1),tr['grade'][:,0],tr['grade'][:,1],tr['solver'],checks,np.arange(512));trials.append(dict(kind=kind,**cfg,fit_oof_mse=float(((prediction-y)**2).mean()),fit_oof_policy=candidate))
  eligible=[t for t in trials if t['fit_oof_policy'] is not None];best=max(eligible,key=lambda t:(t['fit_oof_policy']['sum_three'],-t['fit_oof_mse'],t['fit_oof_policy']['forecast_net_gpu_seconds'])) if eligible else min(trials,key=lambda t:t['fit_oof_mse']);bundle=fit(tr[best['kind']],y,best);score=predict(bundle,cal[best['kind']]).mean(1);select,check=next(iter(GroupKFold(2).split(np.arange(128),groups=cal['groups'])));checkcost=np.zeros(128) if best['kind']=='cheap' else cal['check'];j,r=cal['grade'][:,0],cal['grade'][:,1];chosen=policy(score,j,r,cal['solver'],checkcost,select);profile=None
  if chosen:
   use=score>chosen['threshold'];v=np.where(use[:,None],r,j);test=v[check];floor=np.maximum(j[check].sum(0),r[check].sum(0))-.01*len(check);q=bool((test.sum(0)>=floor).all() and test.sum()>=max(j[check].sum(),r[check].sum()));saving=float((cal['solver'][check]*(~use[check])-checkcost[check]).sum());profile=dict(threshold=chosen['threshold'],check_cases=len(check),check_solve_cases=int(use[check].sum()),check_quality=(100*test.mean(0)).tolist(),check_joint=(100*j[check].mean(0)).tolist(),check_full=(100*r[check].mean(0)).tolist(),check_per_metric_floor=q,check_forecast_net_gpu_seconds=saving,full_calibration_quality=(100*v.mean(0)).tolist(),check_harms_vs_joint=((test-j[check])<0).sum(0).tolist(),check_repairs_vs_joint=((test-j[check])>0).sum(0).tolist(),promising=bool(q and saving>0 and 0<int(use[check].sum())<len(check)));folder=HERE/'heads'/fam;folder.mkdir(parents=True,exist_ok=True);joblib.dump(bundle,folder/'value.joblib');atomic(folder/'CONFIG.json',dict(family=fam,kind=best['kind'],threshold=chosen['threshold'],head_path=str(folder/'value.joblib'),head_sha256=hashlib.sha256((folder/'value.joblib').read_bytes()).hexdigest(),online_teacher=False,observation_point='post_ground_pre_solve'))
  out[fam]=dict(selected=best,trials=trials,calibration_selection=chosen,development_check=profile)
 atomic(HERE/'RESULTS.json',dict(families=out,common_method_promising=all(v['development_check'] and v['development_check']['promising'] for v in out.values()),development_only=True,no_actual_serving_claim=True,no_untouched_test_claim=True))
if __name__=='__main__':
 from pathlib import Path
 main()
