"""CPU-only ablation: aggregate non-degradation versus zero individual harms.

No deployment output: this is a calibration analysis, not a replacement for
matched serving or untouched confirmation. It never changes existing heads.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines')
def main():
 p=argparse.ArgumentParser();p.add_argument('--experiment',default='b151_evidence_value_policy');a=p.parse_args();base=ROOT/'experiments'/a.experiment;result={}
 for family in ['q3','q35','gemma4_e4b']:
  rows=[r for r in map(json.loads,(base/'data'/f'{family}.jsonl').read_text().splitlines()) if r['cascade_split']=='calibration'];eligible=np.array([bool(r['draft'].strip()) for r in rows]);delta=np.array([np.array(r['first_score'])-np.array(r['full_score']) for r in rows]);full=np.array([r['full_gpu_seconds'] for r in rows]);solver=np.array([r['solver_gpu_seconds'] for r in rows]);variants=[]
  for variant,folder in [('base','calibration_base'),('trained','calibration')]:
   values=[json.loads((base/folder/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text()) for r in rows];scores=np.array([v['policy']['probability_A'] for v in values]);cost=np.array([v['policy']['gpu_seconds'] for v in values]);points=[];unique=np.unique(scores[eligible]);margins=np.r_[np.inf,(unique[:-1]+unique[1:])/2,0.]
   for margin in margins:
    accept=eligible&(scores>=margin);net=(delta*accept[:,None]).sum(0)
    if (net>=0).all():points.append({'margin':float(margin) if np.isfinite(margin) else 'inf','accepted':int(accept.sum()),'net_metric_counts':net.tolist(),'saving_forecast_percent':float(100*(accept*solver-cost).sum()/full.sum()),'admitted_individual_harms':int(((delta.min(1)<0)&accept).sum())})
   variants.append({'variant':variant,'selected':max(points,key=lambda x:x['saving_forecast_percent']),'feasible_calibration_thresholds':points})
  result[family]={'alternatives':variants,'best':max(variants,key=lambda x:x['selected']['saving_forecast_percent'])}
 out={'models':result,'constraint':'Each aggregate calibration metric no worse than full pipeline; individual wins may offset losses.','scope':'Reused calibration only; not held-out quality evidence; actual serving required.','existing_frozen_heads_modified':False,'fresh_evaluation_used':False};path=base/'AGGREGATE_THRESHOLD_CONTROL.json';path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({f:v['best'] for f,v in result.items()},default=str))
if __name__=='__main__':main()
