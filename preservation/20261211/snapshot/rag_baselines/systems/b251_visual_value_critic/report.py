"""Development screen only; exact existing answers selected by visual critic."""
import argparse,json
import numpy as np
from sklearn.metrics import roc_auc_score
from systems.b251_visual_value_critic.data import ROOT,HERE,KEYS
from systems.b156_native_source_clean_policy.native import read,atomic

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--public-only',action='store_true');parser.add_argument('--family',choices=['q3','q35']);args=parser.parse_args()
 out={}
 for family in ([args.family] if args.family else ['q3','q35']):
  rows={r['id']:r for r in read(HERE/'data'/(family+'.jsonl')) if r['split']=='calibration'};out[family]={}
  for kind in ['value','adequacy']:
   out[family][kind]={}
   for label in (['public'] if args.public_only else ['public','trained']):
    scores=[json.loads(p.read_text()) for p in sorted((HERE/'calibration'/family/kind/label).glob('*.json'))];assert len(scores)==128
    p=np.asarray([s['policy']['probability_A'] for s in scores]);j=np.asarray([rows[s['id']]['grades']['joint'] for s in scores]);r=np.asarray([rows[s['id']]['grades']['full'] for s in scores]);target=np.asarray([s['target']=='A' for s in scores]);gpu=[];wall=[];solvegpu=[];solvewall=[];jwall=[];planwall=[]
    for s in scores:
     import hashlib
     state=json.loads((ROOT/'experiments/b194_joint_reuse_value/states/calibration'/family/(hashlib.sha256(s['id'].encode()).hexdigest()+'.json')).read_text());trace=state['continuation_trace'];gpu.append(state['generation']['generation_gpu_seconds']+sum(v['generation_gpu_seconds'] for v in trace));jwall.append(state['generation']['wall_seconds']);planwall.append(sum(v['wall_seconds'] for v in trace[:3]));solvegpu.append(trace[-1]['generation_gpu_seconds']);solvewall.append(trace[-1]['wall_seconds'])
    base_gpu=np.asarray(gpu);base_latency=np.maximum(jwall,planwall)+solvewall;cgpu=np.asarray([s['policy']['gpu_seconds'] for s in scores]);cwall=np.asarray([s['policy']['wall_seconds'] for s in scores]);sg=np.asarray(solvegpu);sw=np.asarray(solvewall);options=[]
    unique=np.unique(p);thresholds=np.r_[-1.,(unique[:-1]+unique[1:])/2,2.]
    for threshold in thresholds:
     keep=p>=threshold;v=np.where(keep[:,None],j,r);floor=np.maximum(j.sum(0),r.sum(0))-.01*len(scores);quality=bool((v.sum(0)>=floor).all() and (v.sum(0)>=j.sum(0)).all());new_gpu=base_gpu+cgpu-sg*keep;new_latency=np.maximum(np.asarray(jwall)+cwall,np.asarray(planwall))+sw*(~keep)
     options.append(dict(threshold=float(threshold),keep=int(keep.sum()),counts=v.sum(0).tolist(),percent=dict(zip(KEYS,(100*v.mean(0)).tolist())),delta_vs_joint_counts=(v-j).sum(0).tolist(),delta_vs_reference_counts=(v-r).sum(0).tolist(),quality_qualified=quality,forecast_gpu_saving_percent=float(100*(1-new_gpu.sum()/base_gpu.sum())),forecast_latency_saving_percent=float(100*(1-new_latency.sum()/base_latency.sum()))))
    valid=[v for v in options if v['quality_qualified'] and v['keep']>0];best=max(valid,key=lambda v:(min(v['forecast_gpu_saving_percent'],v['forecast_latency_saving_percent']),sum(v['counts']))) if valid else None
    out[family][kind][label]=dict(target_A_auc=float(roc_auc_score(target,p)),best_quality_qualified=best,any_predicted_cost_quality_gain=bool(best and min(best['forecast_gpu_saving_percent'],best['forecast_latency_saving_percent'])>0),joint_percent=dict(zip(KEYS,(100*j.mean(0)).tolist())),reference_percent=dict(zip(KEYS,(100*r.mean(0)).tolist())),mean_policy_gpu_seconds=float(cgpu.mean()),mean_policy_wall_seconds=float(cwall.mean()),thresholds_examined=len(options))
 filename='PUBLIC_SCREEN.json' if args.public_only else 'RESULTS.json'
 if args.family:filename='PARTIAL_'+args.family+'_'+filename
 atomic(HERE/filename,dict(families=out,calibration_only=True,confirmation_loaded=False,forecasts_not_actual_serving=True,quality_labels_did_not_update_weights=True,scheduling_forecast='Same J parallel SEARCH/LOCATE/GROUND; critic after J on its actor; keep skips SOLVE. Full background planning charged even when kept. Latency max(J+critic,planning)+SOLVE-if-continued. Actual charged cancellation and matched timing still required.'))
if __name__=='__main__':main()
