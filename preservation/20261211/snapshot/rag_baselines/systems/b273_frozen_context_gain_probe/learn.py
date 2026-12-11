"""Source-group CV on FIT only; a tiny linear expected-gain readout."""
import hashlib, json
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from systems.b271_cached_refinement_gain_gate.data import HERE as DATA
from systems.b273_frozen_context_gain_probe.collect import HERE
from systems.b156_native_source_clean_policy.native import read, atomic

def main():
    audit={}
    for family in ['q3','q35']:
        data={r['id']:r for r in read(DATA/'data'/(family+'.jsonl'))};sets={}
        for split,count in [('fit',512),('calibration',128)]:
            rows=[json.loads(p.read_text()) for p in sorted((HERE/'features'/split/family).glob('*.json'))];assert len(rows)==count
            vectors=[]
            for r in rows:
                p=HERE/'features'/split/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.npz');assert hashlib.sha256(p.read_bytes()).hexdigest()==r['feature_sha256'];vectors.append(np.load(p)['hidden'])
            x=np.asarray(vectors,dtype=np.float64);x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12);sets[split]=(rows,x)
        rows,x=sets['fit'];y=np.asarray([np.asarray(data[r['id']]['grades']['full'],dtype=float)-np.asarray(data[r['id']]['grades']['joint'],dtype=float) for r in rows],dtype=float)
        # A known source regression cannot be an accepted safe gain. The original
        # metric labels remain unmodified in the underlying frozen answer bank.
        for i,r in enumerate(rows):
            if data[r['id']]['source_veto']:y[i]=np.minimum(y[i],0)
        groups=[data[r['id']]['source_group_id'] for r in rows];cv=[]
        for alpha in [.01,.1,1.,10.]:
            pred=np.zeros_like(y)
            for train,check in GroupKFold(5).split(x,groups=groups):pred[check]=Ridge(alpha=alpha).fit(x[train],y[train]).predict(x[check])
            cv.append(dict(alpha=alpha,source_group_oof_mse=float(np.mean((pred-y)**2))))
        chosen=min(cv,key=lambda v:(v['source_group_oof_mse'],-v['alpha']));head=Ridge(alpha=chosen['alpha']).fit(x,y);folder=HERE/'heads'/family;folder.mkdir(parents=True,exist_ok=True);np.savez(folder/'head.npz',coef=head.coef_.astype(np.float64),intercept=head.intercept_.astype(np.float64));atomic(folder/'CONFIG.json',dict(kind='L2-normalized frozen final-query vector -> three linear expected metric gains; route score is mean gain.',alphas=[.01,.1,1.,10.],chosen=chosen,cv=cv,fit=512,student_weight_updates=0,source_group_cv=5,head_file_bytes=(folder/'head.npz').stat().st_size,calibration_not_used_for_head_or_alpha_fit=True,serialized_float64_weights_used_for_rowwise_calibration_scoring=True))
        cal,cx=sets['calibration'];stored=np.load(folder/'head.npz');prediction=np.asarray([(stored['coef']@row+stored['intercept']).mean() for row in cx])
        for i,r in enumerate(cal):
            name=hashlib.sha256(r['id'].encode()).hexdigest()+'.json'
            for mode,value in [('public',r['probability_B']),('linear_probe',float(prediction[i]))]:atomic(HERE/'policy_scores'/family/mode/name,dict(id=r['id'],value_score=value,gate_gpu_seconds=r['gate_gpu_seconds'],gate_wall_seconds=r['gate_wall_seconds'],mode=mode,family=family,query_already_contains_ground=True,future_solver_not_observed=True,no_lora_or_student_weight_updates=True,not_actual_full_serving_cost=True))
        audit[family]=json.loads((folder/'CONFIG.json').read_text())
    atomic(HERE/'FIT_RESULTS.json',dict(families=audit,no_quality_or_cost_success_claim=True))

if __name__=='__main__':main()
