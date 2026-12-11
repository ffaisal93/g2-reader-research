"""FIT-only model choice and fixed separate development check; no early-exit claim."""
import hashlib,json
from pathlib import Path
import joblib,numpy as np
from sklearn.model_selection import GroupKFold
from systems.b259_post_ground_value.train import fit,predict
from systems.b261_measured_recovery_augmentation.run import HERE,ROOT,BANK
from systems.b156_native_source_clean_policy.native import read,atomic

def choose(score,j,r,idx):
 unique=np.unique(score[idx]);grid=np.r_[-1e30,(unique[:-1]+unique[1:])/2,1e30];valid=[]
 for tau in grid:
  use=score>tau;v=np.where(use[:,None],r,j)[idx];floor=np.maximum(j[idx].sum(0),r[idx].sum(0))-.01*len(idx)
  if (v.sum(0)>=floor).all() and v.sum()>=max(j[idx].sum(),r[idx].sum()):valid.append(dict(threshold=float(tau),sum_three=int(v.sum()),refined_count=int(use[idx].sum())))
 return max(valid,key=lambda v:(v['sum_three'],-v['refined_count'])) if valid else None

def load(family):
 assert (HERE/'FEATURE_AUDIT_COMPLETE.json').exists(),'Await independent normal-path support-feature audit before training.'
 labels={r['id']:r for r in read(ROOT/'experiments/b251_visual_value_critic/data'/(family+'.jsonl'))};data={}
 augmentation=[r for r in read(HERE/'AUGMENTATION.jsonl') if r['family']==family]
 for split,n in [('fit',512),('calibration',128)]:
  original=[json.loads(p.read_text()) for p in sorted((ROOT/'experiments/b260_observed_candidate_selection/features'/split/family).glob('*.json'))];assert len(original)==n
  records=[dict(r,grades=labels[r['id']]['grades'],source_group_id=labels[r['id']]['source_group_id']) for r in original]
  if split=='fit':records+=augmentation
  data[split]=dict(records=records,cheap=np.asarray([r['measurement']['cheap'] for r in records]),evidence=np.asarray([r['measurement']['cheap']+r['measurement']['evidence'] for r in records]),grade=np.asarray([[r['grades']['joint'],r['grades']['full']] for r in records]),groups=[r['source_group_id'] for r in records])
 assert not set(data['fit']['groups'])&set(data['calibration']['groups'])
 atomic(HERE/('TRAINING_GROUP_AUDIT_'+family+'.json'),dict(original_fit=512,added_rows=len(augmentation),added_source_questions=len({r['source_question_id'] for r in augmentation}),calibration=128,paired_variants_share_source_groups=True,no_evaluation_weight_updates=True))
 return data

def main():
 out={}
 for family in ['q3','q35']:
  data=load(family)
  tr,cal=data['fit'],data['calibration'];y=tr['grade'][:,1]-tr['grade'][:,0];trials=[];folds=list(GroupKFold(5).split(np.arange(len(y)),groups=tr['groups']))
  for kind in ['cheap','evidence']:
   for cfg in [dict(learner='ridge',alpha=a) for a in [1.,10.,100.]]+[dict(learner='boost',alpha=None)]:
    pred=np.zeros(y.shape,float)
    for a,b in folds:pred[b]=predict(fit(tr[kind][a],y[a],cfg),tr[kind][b])
    trials.append(dict(kind=kind,**cfg,mse=float(((pred-y)**2).mean()),fit_policy=choose(pred.mean(1),tr['grade'][:,0],tr['grade'][:,1],np.arange(len(y)))))
  eligible=[r for r in trials if r['fit_policy']];best=max(eligible,key=lambda r:(r['fit_policy']['sum_three'],-r['mse'])) if eligible else min(trials,key=lambda r:r['mse']);bundle=fit(tr[best['kind']],y,best);score=predict(bundle,cal[best['kind']]).mean(1);select,check=next(iter(GroupKFold(2).split(np.arange(128),groups=cal['groups'])));j,r=cal['grade'][:,0],cal['grade'][:,1];chosen=choose(score,j,r,select);profile=None
  if chosen:
   use=score>chosen['threshold'];v=np.where(use[:,None],r,j);q=v[check];floor=np.maximum(j[check].sum(0),r[check].sum(0))-.01*len(check);qual=bool((q.sum(0)>=floor).all() and q.sum()>max(j[check].sum(),r[check].sum()));profile=dict(check_cases=len(check),check_refined_count=int(use[check].sum()),check_percent=(100*q.mean(0)).tolist(),check_joint_percent=(100*j[check].mean(0)).tolist(),check_full_percent=(100*r[check].mean(0)).tolist(),repairs_vs_joint=((q-j[check])>0).sum(0).tolist(),harms_vs_joint=((q-j[check])<0).sum(0).tolist(),promising=qual and bool(0<use[check].sum()<len(check)),calibration_percent=(100*v.mean(0)).tolist(),mean_checker_gpu_seconds=float(np.mean([z['measurement']['gpu_seconds'] for z in cal['records']])) if best['kind']=='evidence' else 0.)
   folder=HERE/'heads'/family;folder.mkdir(parents=True,exist_ok=True);joblib.dump(bundle,folder/'head.joblib');atomic(folder/'CONFIG.json',dict(family=family,kind=best['kind'],threshold=chosen['threshold'],observation='after_both_answers',teacher_online=False))
  out[family]=dict(selected=best,trials=trials,selection=chosen,development_check=profile)
 atomic(HERE/'RESULTS.json',dict(families=out,common_method_promising=all(v['development_check'] and v['development_check']['promising'] for v in out.values()),development_only=True,no_early_exit_claim=True,no_actual_serving_claim=True,all_refinement_cost_already_paid=True))
if __name__=='__main__':main()
