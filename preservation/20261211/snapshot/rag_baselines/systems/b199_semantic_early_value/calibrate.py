"""Select a threshold on CAL only; charge the additional encoder forward."""
import json
from pathlib import Path
import numpy as np
from systems.b156_native_source_clean_policy.native import atomic
from systems.b191_joint_first_value.collect import ROOT,HERE as BANK
HERE=ROOT/'experiments/b199_semantic_early_value'

def main():
    result={}
    for family in ['q3','q35']:
        paths=sorted((HERE/'calibration'/family).glob('*.json'));assert len(paths)==128,(family,len(paths));r=[json.loads(p.read_text()) for p in paths]
        g=np.asarray([x['grades'] for x in r]);scores=np.asarray([np.mean(x['prediction']) for x in r]);order=np.argsort(-scores,kind='stable');fc=[];fl=[];jc=[];jl=[]
        for p in paths:
            exp='b178_solver_prefill_value' if family=='q3' else 'b186_marginal_metric_value';base=json.loads((ROOT/'experiments'/exp/'calibration_serving'/family/p.name).read_text())['modes']['always_reference'];fc.append(base['gpu_seconds']);fl.append(base['response_seconds'])
            exp='b188_q3_single_call_calibration' if family=='q3' else 'b187_single_call_calibration';j=json.loads((ROOT/'experiments'/exp/'records'/family/p.name).read_text())['arms']['joint_aligned_visual_priority'];jc.append(j['generation_gpu_seconds']);jl.append(j['wall_seconds'])
        fc,fl,jc,jl=map(np.asarray,[fc,fl,jc,jl]);ec=np.asarray([x['encoder_gpu_seconds'] for x in r]);el=np.asarray([x['encoder_response_seconds'] for x in r]);options=[]
        for n in range(129):
            if 0<n<128 and scores[order[n-1]]==scores[order[n]]:continue
            use=np.zeros(128,dtype=bool);use[order[:n]]=True;v=np.where(use[:,None],g[:,1],g[:,0]);delta=(v-g[:,0]).sum(0);cost=jc.sum()+ec.sum()+fc[use].sum();lat=jl.sum()+el.sum()+fl[use].sum()
            if (delta>=0).all() and cost<=.95*fc.sum() and lat<=.95*fl.sum():options.append(dict(n=n,delta=delta.tolist(),sum_gain=int(delta.sum()),gpu=float(cost),lat=float(lat)))
        best=max(options,key=lambda v:(v['sum_gain'],-v['gpu'])) if options else dict(n=0,delta=[0,0,0],sum_gain=0,gpu=float(jc.sum()+ec.sum()),lat=float(jl.sum()+el.sum()))
        n=best['n'];tau=float((scores[order[n-1]]+scores[order[n]])/2) if 0<n<128 else (1e30 if n==0 else -1e30);use=scores>tau;v=np.where(use[:,None],g[:,1],g[:,0])
        result[family]=dict(threshold=tau,continue_cases=int(use.sum()),joint_quality_percent=(100*g[:,0].mean(0)).tolist(),adaptive_quality_percent=(100*v.mean(0)).tolist(),
            delta_vs_joint_counts=(v-g[:,0]).sum(0).tolist(),forecast_gpu_saving_vs_full_percent=100*(1-best['gpu']/fc.sum()),forecast_latency_saving_vs_full_percent=100*(1-best['lat']/fl.sum()),
            encoder_forward_charged=True,mean_encoder_gpu_seconds=float(ec.mean()),calibration_only=True,confirmation_used=False,forecast_only=True)
    atomic(HERE/'CALIBRATION_RESULTS.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
