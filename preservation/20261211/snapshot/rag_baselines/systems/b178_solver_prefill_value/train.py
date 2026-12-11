"""FIT-group CV probes of actual solver prefill; held-out threshold only."""
import hashlib,json,time
import joblib,numpy as np
from sklearn.metrics import roc_auc_score
from systems.b178_solver_prefill_value.data import HERE,ROOT,SOURCE,quality
from systems.b164_cheap_first_native.train import vector,select,predict
from systems.b156_native_source_clean_policy.native import atomic


def main(families=None):
    result={};families=families or ['q3','q35','gemma4_e4b']
    for family in families:
        paths=sorted((HERE/'states/fit'/family).glob('*.json'));assert len(paths)==512,(family,len(paths))
        records=[json.loads(p.read_text()) for p in paths]
        usable=[(p,r) for p,r in zip(paths,records) if r['eligible']]
        ys=[];groups=[]
        for p,r in usable:
            before,after=quality(family,r['id'],'fit');ys.append(int((after>before).any()));groups.append(r['source_group_id'])
        arrays={kind:np.asarray([vector(p.with_suffix('.npz'),kind) for p,r in usable]) for kind in ['metadata','uncertainty','state']}
        tick=time.perf_counter();bundle,trials,best=select(arrays,np.asarray(ys),np.asarray(groups))
        folder=HERE/'heads'/family;folder.mkdir(parents=True,exist_ok=True);joblib.dump(bundle,folder/'value.joblib')
        atomic(folder/'TRAINING_RESULT.json',dict(eligible=len(ys),source_groups=len(set(groups)),selected=best,trials=trials,
            source_group_FIT_CV_only=True,calibration_weight_updates=False,seconds=time.perf_counter()-tick,
            actual_solver_prompt_prefill_not_NLI_or_draft_generation=True))
        cpaths=sorted((HERE/'states/calibration'/family).glob('*.json'));assert len(cpaths)==128
        calibration=[json.loads(p.read_text()) for p in cpaths];scores={};before={};after={};eligible=[];costs={};prefixcost=0.;total=0.
        for p,r in zip(cpaths,calibration):
            qid=r['id'];b,a=quality(family,qid,'calibration');before[qid]=b;after[qid]=a
            scores[qid]=float(predict(bundle,vector(p.with_suffix('.npz'),best['configuration']['feature_set'])[None])[0]) if r['eligible'] else 1e30
            if r['eligible']:eligible.append(qid)
            ref=json.loads((ROOT/'experiments/b158_native_continuation_value/reference'/family/p.name).read_text())['reference']
            costs[qid]=next(v['generation_gpu_seconds'] for v in ref['trace'] if v['stage']=='solve');total+=ref['gpu_seconds']
            prefixcost+=r['generation']['generation_gpu_seconds']+r['generation']['feature_gpu_seconds']
        boundary=min([scores[q] for q in eligible if (after[q]>before[q]).any()],default=1.)
        accepted=[q for q in eligible if scores[q]<boundary];upper=max([scores[q] for q in accepted],default=-1.)
        threshold=(upper+boundary)/2;delta=sum((before[q]-after[q] for q in accepted),np.zeros(3,dtype=int))
        risk=[int((after[q]>before[q]).any()) for q in eligible]
        net=100*(sum(costs[q] for q in accepted)-prefixcost)/total
        for p,r in zip(cpaths,calibration):
            atomic(HERE/'calibration'/family/p.name,dict(id=r['id'],eligible=r['eligible'],probability_continue=scores[r['id']],accepted=r['id'] in accepted))
        head=dict(family=family,feature_set=best['configuration']['feature_set'],threshold=threshold,
            value_path=str(folder/'value.joblib'),value_sha256=hashlib.sha256((folder/'value.joblib').read_bytes()).hexdigest(),
            profile='full' if family=='q35' else 'fusion',confirmation_used=False,calibration_weight_updates=False)
        atomic(HERE/'calibrated'/family/'selected.json',head)
        result[family]=dict(accepted=len(accepted),quality_delta_counts=delta.tolist(),risk_AUC=float(roc_auc_score(risk,[scores[q] for q in eligible])),
            feature_set=head['feature_set'],net_gpu_forecast_percent=net,first_token_capture_cost_charged_on_all_cases=True,
            rejected_real_integration_will_not_repeat_solver_prefill=True,actual_integrated_timing_required=True,
            conservative_forecast_counts_common_prefill_as_extra_work=True)
        print(json.dumps(dict(family=family,development_screen=result[family])),flush=True)
    atomic(HERE/('DEVELOPMENT_SCREEN.json' if len(families)==3 else 'PARTIAL_SCREEN_'+'_'.join(families)+'.json'),dict(models=result,
        all_model_screen_promising=len(families)==3 and all(v['accepted']>0 and v['net_gpu_forecast_percent']>=5 for v in result.values()),
        confirmation_used=False,quality_cost_success_demonstrated=False))


if __name__=='__main__':main()
