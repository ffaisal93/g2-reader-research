"""Predeclared exact-output and fixed-cohort cost acceptance."""
import json,hashlib
import numpy as np
from systems.b250_exact_parallel_graph.collect import HERE,ROOT
from systems.b226_discrete_controller_cost_panel.report import interval
from systems.b156_native_source_clean_policy.native import atomic

def main():
 freeze=json.loads((HERE/'FROZEN.json').read_text());assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in freeze['frozen_code'].items())
 out={}
 for family in ['q3','q35']:
  parity=[json.loads(p.read_text()) for p in (HERE/'records'/family).glob('*.json')];rows=[json.loads(p.read_text()) for p in (HERE/'cost'/family).glob('*.json')]
  assert len(parity)==200 and len(rows)==32,(family,len(parity),len(rows))
  costs={}
  for key in ['gpu_seconds','response_seconds']:
   before=float(np.mean([r['modes']['reference'][key] for r in rows]));after=float(np.mean([r['modes']['adaptive'][key] for r in rows]));costs[key]=dict(reference_mean=before,graph_mean=after,saving_percent=100*(1-after/before),source_bootstrap=interval(rows,key,'source',250),host_bootstrap=interval(rows,key,'host',251))
  exact=all(all(r['checks'].values()) for r in parity+rows);passed=all(c['saving_percent']>=5 and min(c['source_bootstrap']['saving_percentile95'][0],c['host_bootstrap']['saving_percentile95'][0])>0 for c in costs.values())
  out[family]=dict(exact_output_cases=200,matched_parallel_cost_cases=32,all_five_role_bytes_identical=exact,answer_quality_identical_to_frozen_reference_by_output_identity=exact,cost=costs,passes_cost=passed,verified_cost_and_output_preservation=exact and passed)
 atomic(HERE/'RESULTS.json',dict(families=out,verified_both_families=all(v['verified_cost_and_output_preservation'] for v in out.values()),scope='Native 2B five-role reference, 200 source-disjoint questions/model. Warm two-resident-replica latency and summed generation GPU intervals. Excludes graph capture/cold load, energy and continuous batching. Execution optimization; semantic router remains unverified. Full2271 benchmark not rerun.'))
if __name__=='__main__':main()
