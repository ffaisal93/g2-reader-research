"""Confidence coverage against held-out planner actions; not final QA proof."""
import json,time
import numpy as np
from systems.b206_page_relevance_encoder.data import HERE,ROOT

def main():
 while not all(len(list((HERE/'calibration'/f).glob('*.json')))==128 for f in ['q3','q35']):time.sleep(25)
 out={}
 for f in ['q3','q35']:
  rows=[json.loads(p.read_text()) for p in sorted((HERE/'calibration'/f).glob('*.json'))];confidence=np.array([r['confidence'] for r in rows]);correct=np.array([r['prediction']==r['truth'] for r in rows]);options=[]
  for threshold in [float('inf'),*sorted(set(confidence.tolist()))]:
   use=confidence>=threshold
   if not ((~correct)&use).any():options.append((int(use.sum()),float(threshold)))
  n,threshold=max(options,key=lambda x:(x[0],x[1]));use=confidence>=threshold;cost=[];saved=[]
  for r,on in zip(rows,use):
   import hashlib
   state=json.loads((ROOT/'experiments/b194_joint_reuse_value/states/calibration'/f/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text());cost.append(state['generation']['generation_gpu_seconds']+sum(v['generation_gpu_seconds'] for v in state['continuation_trace']));saved.append(sum(v['generation_gpu_seconds'] for v in state['continuation_trace'][:2])*int(on)-r['encoder_gpu_seconds'])
  out[f]=dict(exact_mask_accuracy=float(correct.mean()),accepted=n,threshold=threshold if np.isfinite(threshold) else 1e30,accepted_exact_mask_errors=int(((~correct)&use).sum()),mean_encoder_gpu_seconds=float(np.mean([r['encoder_gpu_seconds'] for r in rows])),forecast_gpu_saving_percent=float(100*sum(saved)/sum(cost)),accepted_masks_by_question={r['id']:dict(use_proxy=bool(on),mask=r['prediction']) for r,on in zip(rows,use)},threshold_calibrated_on_action_labels_only=True)
 p=HERE/'RESULTS.json';p.write_text(json.dumps(dict(families=out,source_disjoint_calibration=True,confirmation_used=False,not_a_QA_or_actual_cost_success_claim=True,reference='Original five-call joint-draft reuse pipeline',fast_graph='149M page selector -> (joint draft || selected-page GROUND) -> preserving SOLVE',fallback='Original generative SEARCH+LOCATE pipeline when proxy is uncertain',scope='CAL threshold maximizes zero-observed-action-error coverage; this is not a population error guarantee.'),indent=2)+'\n');print(p)
if __name__=='__main__':main()
