"""Fixed conservative selection rule, public train/dev CAL only."""
import hashlib,json
import numpy as np
import torch
from systems.b156_native_source_clean_policy.native import ROOT,atomic,write
from systems.b311_all_expert_role_readouts.run import observations
from systems.b320_cheap_fusion_option.collect import HERE
def cuts(values):
    v=sorted(set(map(float,values)))
    # Standard empirical split midpoints avoid cutpoints only one floating
    # point ULP away from a calibration observation. Endpoints compile exits.
    return [0.]+[a+(b-a)/2 for a,b in zip(v,v[1:])]+[1.000001]
def main():
    baseline=json.loads((ROOT/'experiments/b313_all_expert_adequacy_exit/RESULTS.json').read_text())['models'];mapping=json.loads((HERE/'teacher/PRIMARY_MAP.json').read_text());result={}
    for f in ['q3','q35','gemma4_e4b']:
        allrows=observations(f);cal=np.array([r['subset']!='check' for r in allrows]);rows=[r for r in allrows if r['subset']!='check'];assert len(rows)==134;cfg=json.loads((ROOT/'experiments/b317_shared_adaptive_serving/frozen'/(f+'.json')).read_text());rank=torch.load(cfg['ranking_head'],weights_only=True);absolute=torch.load(cfg['absolute_head'],weights_only=True);hidden=[];targets=[];texts=[];wf=[]
        for r in rows:
            p=HERE/'records'/f/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json');v=json.loads(p.read_text());assert v['complete'] and v['feature_sha256']==hashlib.sha256(p.with_suffix('.npz').read_bytes()).hexdigest();h=np.load(p.with_suffix('.npz'))['hidden'];hidden.append(np.concatenate([r['source_features']['adapted'],h[None,:]],0));g=json.loads((HERE/'teacher/primary'/(mapping[f+'::'+r['id']]+'.json')).read_text());assert all(isinstance(g['judge'][k],bool) for k in ['correct','factually_correct','complete']);assert not v['answer'].strip() or g['finish_reason']=='stop';targets.append(r['quality'].tolist()+[[int(g['judge'][k]) for k in ['correct','factually_correct','complete']]]);texts.append(r['answers']+[v['answer']]);wf.append(v['generation']['output_tokens'])
        h=np.array(hidden);y=np.array(targets);legacy=np.array([r['source_features']['adapted'] for r in allrows]);legacy_u=(legacy@rank['weight'].numpy().T).mean(2);legacy_p=torch.sigmoid(torch.nn.functional.linear(torch.tensor(legacy,dtype=absolute['weight'].dtype),absolute['weight'],absolute['bias'])).numpy();u=np.concatenate([legacy_u[cal],(h[:,4:]@rank['weight'].numpy().T).mean(2)],1);new_p=torch.sigmoid(torch.nn.functional.linear(torch.tensor(h[:,4:],dtype=absolute['weight'].dtype),absolute['weight'],absolute['bias'])).numpy();prob=np.concatenate([legacy_p[cal],new_p],1);adequacy=prob.min(2);idx=np.arange(134)
        for i,tt in enumerate(texts):
            for k,text in enumerate(tt):
                if not text.strip():u[i,k]=-np.inf
        start=np.argmax(u[:,:2],1)
        for i,tt in enumerate(texts):
            if not tt[1].strip() or tt[1]==tt[0]:start[i]=0
        work=np.array([[r['work'][a] for a in ['joint','text','refined','fusion']] for r in rows]);search=np.array([r['work']['search'] for r in rows]);wf=np.array(wf);reference=work[:,0]+search+work[:,2];fixed=y.sum(0);strict_target=int(fixed[:,0].max());avg_target=int(fixed.sum(1).max());floor=np.array(baseline[f]['summary']['calibration']['counts']);profiles=[];states={};gap=adequacy[idx,start]
        # Verify that disabling the new tier recovers the frozen B313 outputs.
        expand=gap<baseline[f]['chosen']['threshold'];later=np.argmax(u[:,:3],1);oldroute=np.where(expand,later,start);assert np.array_equal(y[idx,oldroute].sum(0),floor)
        tfs=cuts(gap)
        for tf in tfs:
            fused=gap<tf;mid=np.where(fused&(u[:,4]>u[idx,start]),4,start);midgap=adequacy[idx,mid];trs=cuts(midgap)
            for tr in trs:
                refined=midgap<tr;route=np.where(refined&(u[:,2]>u[idx,mid]),2,mid);count=y[idx,route].sum(0);spent=work[:,0]+work[:,1]+fused*wf+refined*(search+work[:,2]);qualifies=bool(np.all(count>=floor) and count[0]>=strict_target and count.sum()>=avg_target and spent.sum()<=reference.sum());record=dict(tau_f=tf,tau_r=tr,counts=count.tolist(),qualifies=qualifies,generated_tokens=int(spent.sum()),fusion_expansions=int(fused.sum()),planning_expansions=int(refined.sum()))
                profiles.append(record)
                if qualifies:states[(tf,tr)]=dict(route=route.tolist(),fusion=fused.tolist(),refinement=refined.tolist())
        candidates=[r for r in profiles if r['qualifies']];chosen=max(candidates,key=lambda r:(r['counts'][0],sum(r['counts']),-r['generated_tokens'])) if candidates else None;control_names=['joint','text','refined','fusion','cheap_fusion'];result[f]=dict(chosen=chosen,baseline_B313_counts=floor.tolist(),fixed_counts={a:fixed[k].tolist() for k,a in enumerate(control_names)},strict_target=strict_target,best_fixed_avg3_sum=avg_target,reference_generated_tokens=int(reference.sum()),qualified_profiles=len(candidates),calibration_only=True)
        if chosen:atomic(HERE/'calibrated'/(f+'.json'),dict(frozen_source_configuration=cfg,chosen=chosen,decisions_for_CAL_diagnosis_only=states[(chosen['tau_f'],chosen['tau_r'])],no_online_lookup_allowed=True))
        write(HERE/'profiles'/(f+'.jsonl'),profiles)
    atomic(HERE/'RESULTS.json',dict(models=result,common_CAL_signal=all(v['chosen'] for v in result.values()),no_test_or_B318_outcomes_used_for_selection=True,three_existing_metrics_preserved_on_CAL=True,not_actual_cost_or_success_evidence=True));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
