"""Use the already-required joint draft, rather than adding a text trial.

CPU-only native TRAIN/validation screen using existing exact states and labels.
Absolute all3 correctness is easier supervision than future correction gain.
Primary-only targets require source audits before any success claim.
"""
import hashlib,json
import numpy as np
from sklearn.metrics import roc_auc_score
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b287_adequacy_cascade.train import observable_features
HERE=ROOT/'experiments/b289_existing_draft_adequacy'
BANK=ROOT/'experiments/b194_joint_reuse_value'

def main():
    splits={r['id']:r['split'] for r in read(ROOT/'experiments/b287_adequacy_cascade/SPLIT.jsonl')};rows=[r for r in read(ROOT/'experiments/b286_representative_training_actors/INPUTS.jsonl') if r['curriculum']=='native_fit' and splits[r['id']]!='purged_source_overlap'];fit=np.asarray([splits[r['id']]=='fit' for r in rows]);valid=~fit;mapping=json.loads((BANK/'teacher/MAP.json').read_text());results={}
    def quality(uid):
        g=json.loads((BANK/'teacher/primary'/(uid+'.json')).read_text())['judge'];return [int(g[k]) for k in ['correct','factually_correct','complete']]
    for family in ['q3','q35']:
        h=[];u=[];j=[];ref=[]
        for r in rows:
            path=BANK/'states/fit'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json');v=json.loads(path.read_text());assert v['complete']
            with np.load(path.with_suffix('.npz')) as a:h.append(a['hidden'].astype(float));u.append(a['uncertainty'].astype(float))
            j.append(quality(mapping['fit::'+family+'::joint::'+r['id']]));ref.append(quality(mapping['fit::'+family+'::full::'+r['id']]))
        h=np.asarray(h);j=np.asarray(j);ref=np.asarray(ref);y=np.all(j,axis=1).astype(float);blocks=list(np.split(h,3,axis=1));meta=np.concatenate([np.asarray(u),np.asarray([list(observable_features(r).values()) for r in rows])],1);mean=meta[fit].mean(0);std=np.maximum(meta[fit].std(0),1e-6);blocks.append((meta-mean)/std);scales=[max(1e-8,float(np.sqrt(np.square(b[fit]).sum(1).mean()))) for b in blocks];x=np.concatenate([b/s for b,s in zip(blocks,scales)]+[np.ones((len(rows),1))],1);xf=x[fit];coef=xf.T@np.linalg.solve(xf@xf.T+np.eye(int(fit.sum())),y[fit]);p=np.clip(x@coef,0,1);profiles=[]
        for threshold in [0,.25,.5,.75,1,float('inf')]:
            keep=p>threshold;policy=np.where(keep[:,None],j,ref);target=np.maximum(j[valid].sum(0),ref[valid].sum(0));counts=policy[valid].sum(0);profiles.append(dict(threshold=threshold,early_exits=int(keep[valid].sum()),counts=counts.tolist(),feasible_against_both_joint_and_full=bool(np.all(counts>=target))))
        feasible=[v for v in profiles if v['feasible_against_both_joint_and_full']];chosen=max(feasible,key=lambda v:v['early_exits']) if feasible else None;folder=HERE/family;folder.mkdir(parents=True,exist_ok=True);np.savez(folder/'weights.npz',coefficients=coef,scales=np.asarray(scales),metadata_mean=mean,metadata_std=std);write(folder/'SCORES.jsonl',[dict(id=r['id'],split=splits[r['id']],adequacy=float(p[i]),primary_target=int(y[i])) for i,r in enumerate(rows)]);results[family]=dict(train=int(fit.sum()),validation=int(valid.sum()),train_positives=int(y[fit].sum()),validation_positives=int(y[valid].sum()),auc=float(roc_auc_score(y[valid],p[valid])) if len(set(y[valid]))==2 else None,joint_counts=j[valid].sum(0).tolist(),full_counts=ref[valid].sum(0).tolist(),profiles=profiles,chosen=chosen,nontrivial_quality_screen_passed=bool(chosen and 0<chosen['early_exits']<int(valid.sum())))
    atomic(HERE/'RESULTS.json',dict(models=results,primary_only_supervision=True,source_audits_required=True,source_disjoint_internal_train_validation=True,no_new_model_calls_or_weight_updates_to_base_readers=True,not_a_quality_cost_success=True,scope='Native TRAIN questions only; no human chart or Gemma states in this screen.',execution='J and SEARCH may run in parallel as the reference. First controlled runtime would still finish SEARCH/LOCATE/GROUND and skip only final SOLVE on exits, avoiding cancellation and scheduling confounds. Need actual warm measurement including feature overhead.'))
    print(json.dumps(results))

if __name__=='__main__':main()
