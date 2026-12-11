"""Matched warmed CAL costs with source- and host-clustered uncertainty."""
import json,time
import numpy as np
from systems.b156_native_source_clean_policy.native import atomic
from systems.b214_calibrated_discrete_controller.serve import ROOT
HERE=ROOT/'experiments/b226_discrete_controller_cost_panel'
def interval(rows,key,cluster,seed):
 a=np.array([r['modes']['adaptive'][key] for r in rows]);b=np.array([r['modes']['reference'][key] for r in rows]);groups=[r['source_group_id'] if cluster=='source' else r['modes']['reference']['measurement_provenance']['host'] for r in rows];unique=sorted(set(groups));indices=np.array([unique.index(v) for v in groups]);rng=np.random.default_rng(seed);samples=[]
 for _ in range(2000):
  weights=np.bincount(rng.integers(0,len(unique),len(unique)),minlength=len(unique))[indices]
  samples.append(100*(1-(weights*a).sum()/(weights*b).sum()))
 return dict(cluster=cluster,clusters=len(unique),saving_percentile95=np.percentile(samples,[2.5,97.5]).tolist())
def main():
 while not all(len(list((HERE/'smoke'/f).glob('*.json')))==32 for f in ['q3','q35']):time.sleep(20)
 result={}
 for f in ['q3','q35']:
  rows=[json.loads(p.read_text()) for p in sorted((HERE/'smoke'/f).glob('*.json'))];out={}
  for key in ['gpu_seconds','response_seconds']:
   ref=np.mean([r['modes']['reference'][key] for r in rows]);new=np.mean([r['modes']['adaptive'][key] for r in rows]);out[key]=dict(reference_mean=float(ref),controller_mean=float(new),saving_percent=float(100*(1-new/ref)),source_bootstrap=interval(rows,key,'source',226),host_bootstrap=interval(rows,key,'host',227))
  result[f]=dict(cases=len(rows),all_reproduction_checks_pass=all(all(r['checks'].values()) for r in rows),cost=out,exceeds5percent_with_positive_both_bootstrap_lower_bounds=all(v['saving_percent']>=5 and min(v['source_bootstrap']['saving_percentile95'][0],v['host_bootstrap']['saving_percentile95'][0])>0 for v in out.values()))
 atomic(HERE/'RESULTS.json',dict(families=result,calibration_only=True,confirmation_used=False,quality_not_retested_here=True,no_new_quality_claim=True,scope='Active generation GPU seconds and warmed response latency with two resident replicas; not allocation/energy/cold-load/continuous-batching throughput.'))
if __name__=='__main__':main()
