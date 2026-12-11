import json
import numpy as np
from systems.b243_frozen_native_controller.collect import HERE
from systems.b156_native_source_clean_policy.native import atomic
from systems.b226_discrete_controller_cost_panel.report import interval
out={}
for f in ['q3','q35']:
 rows=[json.loads(p.read_text()) for p in sorted((HERE/'cost'/f).glob('*.json'))];assert len(rows)==32
 for r in rows:r['modes']['adaptive']=r['modes']['controller']
 cost={}
 for k in ['gpu_seconds','response_seconds']:
  ref=float(np.mean([r['modes']['reference'][k] for r in rows]));new=float(np.mean([r['modes']['controller'][k] for r in rows]));cost[k]=dict(reference_mean=ref,controller_mean=new,saving_percent=100*(1-new/ref),source_bootstrap=interval(rows,k,'source',243),host_bootstrap=interval(rows,k,'host',244))
 cached_parity=[];score_parity=[]
 for r in rows:
  import hashlib
  p=HERE/'records'/f/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json');v=json.loads(p.read_text()) if p.exists() else {};cached_parity.append(v.get('answer')==r['modes']['controller']['answer']);a=v.get('comparison_score');b=r['modes']['controller'].get('comparison_score');score_parity.append((a is None and b is None) or (isinstance(a,(int,float)) and isinstance(b,(int,float)) and abs(a-b)<1e-6))
 out[f]=dict(cases=len(rows),all_runtime_checks=all(all(r['checks'].values()) for r in rows) and all(score_parity),all_comparator_score_reproduction=all(score_parity),all_cached_candidate_reproduction=all(cached_parity),cost=cost,passes_cost_criteria=all(v['saving_percent']>=5 and min(v['source_bootstrap']['saving_percentile95'][0],v['host_bootstrap']['saving_percentile95'][0])>0 for v in cost.values()))
atomic(HERE/'COST_RESULTS.json',dict(families=out,confirmation_cohort=True,scope='Summed generation CUDA-event intervals and warmed response latency, two resident replicas. Excludes cold load and allocation; not energy or continuous-batching throughput.'))
