"""One small CPU-only ablation: local operator experience vs linear prediction."""
import hashlib, json, shutil
import numpy as np
from sklearn.model_selection import GroupKFold
from systems.b273_frozen_context_gain_probe.collect import HERE as FEATURES, DATA
from systems.b156_native_source_clean_policy.native import ROOT, read, atomic
HERE=ROOT/'experiments/b275_contextual_case_memory'

def predict(x,y,groups,queries,k):
    predictions=[]
    for query in queries:
        order=np.argsort(-(x@query),kind='stable');used=set();neighbors=[]
        for index in order:
            if groups[index] in used:continue
            used.add(groups[index]);neighbors.append(index)
            if len(neighbors)==k:break
        assert len(neighbors)==k
        predictions.append(y[neighbors].mean(0))
    return np.asarray(predictions)

def main():
    assert (FEATURES/'FIT_RESULTS.json').exists();audit={}
    for family in ['q3','q35']:
        data={r['id']:r for r in read(DATA/'data'/(family+'.jsonl'))};sets={}
        for split,count in [('fit',512),('calibration',128)]:
            records=[json.loads(p.read_text()) for p in sorted((FEATURES/'features'/split/family).glob('*.json'))];assert len(records)==count;vectors=[]
            for r in records:
                p=FEATURES/'features'/split/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.npz');assert hashlib.sha256(p.read_bytes()).hexdigest()==r['feature_sha256'];vectors.append(np.load(p)['hidden'])
            x=np.asarray(vectors,dtype=np.float64);x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12);sets[split]=records,x
        rows,x=sets['fit'];groups=[data[r['id']]['source_group_id'] for r in rows];y=np.asarray([np.asarray(data[r['id']]['grades']['full'],dtype=float)-np.asarray(data[r['id']]['grades']['joint'],dtype=float) for r in rows])
        for i,r in enumerate(rows):
            if data[r['id']]['source_veto']:y[i]=np.minimum(y[i],0)
        cv=[]
        for k in [8,16,32,64]:
            pred=np.zeros_like(y)
            for train,check in GroupKFold(5).split(x,groups=groups):pred[check]=predict(x[train],y[train],[groups[i] for i in train],x[check],k)
            cv.append(dict(neighbors=k,target_paper_group_oof_mse=float(np.mean((pred-y)**2))))
        choice=min(cv,key=lambda v:(v['target_paper_group_oof_mse'],-v['neighbors']));folder=HERE/'heads'/family;folder.mkdir(parents=True,exist_ok=True);np.savez(folder/'memory.npz',x=x,y=y,groups=np.asarray(groups));atomic(folder/'CONFIG.json',dict(kind='Cosine nearest-context outcomes; at most one neighbor per TRAIN target paper.',selected=choice,cv=cv,memory_bytes=(folder/'memory.npz').stat().st_size,fit=512,student_weight_updates=0,calibration_not_used_for_k_or_memory_fit=True,group_cv_does_not_claim_all_distractor_documents_are_separated=True))
        cal,cx=sets['calibration'];scores=predict(x,y,groups,cx,choice['neighbors']).mean(1)
        for i,r in enumerate(cal):atomic(HERE/'policy_scores'/family/'case_memory'/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json'),dict(id=r['id'],family=family,mode='case_memory',value_score=float(scores[i]),gate_gpu_seconds=r['gate_gpu_seconds'],gate_wall_seconds=r['gate_wall_seconds'],cpu_neighbor_selection_cost_not_yet_measured=True,no_new_model_forward=True,no_future_solver_answer_observed=True))
        for mode in ['public','linear_probe']:
            dest=HERE/'policy_scores'/family/mode;dest.mkdir(parents=True,exist_ok=True)
            for p in (FEATURES/'policy_scores'/family/mode).glob('*.json'):shutil.copyfile(p,dest/p.name)
        audit[family]=json.loads((folder/'CONFIG.json').read_text())
    atomic(HERE/'FIT_RESULTS.json',dict(families=audit,no_routing_quality_or_serving_success_claim=True))

if __name__=='__main__':main()
