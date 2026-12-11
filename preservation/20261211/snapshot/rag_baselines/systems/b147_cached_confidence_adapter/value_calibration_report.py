"""Measured calibration audit for the promising continuation-value control.

Never describes a tied imperfect answer as correct. Requires every admitted
candidate to be no worse than its actual full-reference answer in all metrics.
"""
import hashlib,json
import numpy as np
from systems.b138_state_aware_cascade.canonical import key
from systems.b139_shared_prefix_controller.run import ROOT,atomic
HERE=ROOT/'experiments/b149_continuation_value_control'
KEYS=['correct','factually_correct','complete']
def grade(qid,text):
    if not text.strip():return np.zeros(3,dtype=int)
    uid=key(qid,text)
    for folder in ['b146_cached_confidence_probe/primary/judgments','b144_primary_aligned_controller/primary/judgments']:
        path=ROOT/'experiments'/folder/('anonymous__'+uid+'.json')
        if path.exists():
            j=json.loads(path.read_text())['judge'];return np.array([int(j[k]) for k in KEYS])
    return None
def main():
    rows=[r for r in map(json.loads,(ROOT/'experiments/b143_clean_adaptive_controller/CLEAN_GENERATION.jsonl').read_text().splitlines()) if r['cascade_split']=='calibration'];rows=sorted(rows,key=lambda r:hashlib.sha256(('b146-native-serving-v1'+r['id']).encode()).hexdigest())[:24];family='gemma4_e4b';records=[json.loads((HERE/'calibration_serving/timing'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text()) for r in rows];bg=np.mean([v['always_reference']['gpu_seconds'] for v in records]);bl=np.mean([v['always_reference']['response_seconds'] for v in records]);points=[]
    for prefix in ['direct','text','reference_prefix']:
        mode='adaptive_'+prefix;unverified=[];harms=[];different_rejections=[];exits=0;delta=[]
        for r in records:
            a=r[mode];b=r['always_reference']
            if a['exit_stage']=='full':
                if a['answer'].strip()!=b['answer'].strip():different_rejections.append(r['id'])
                delta.append(np.zeros(3));continue
            exits+=1;ga=grade(r['id'],a['answer']);gb=grade(r['id'],b['answer'])
            if ga is None or gb is None:unverified.append(r['id']);continue
            d=ga-gb;delta.append(d)
            if (d<0).any():harms.append(r['id'])
        g=float(np.mean([v[mode]['gpu_seconds'] for v in records]));l=float(np.mean([v[mode]['response_seconds'] for v in records]));saving=float(100*(1-g/bg));latency=float(100*(1-l/bl));verified=not(unverified or harms or different_rejections);points.append({'prefix':prefix,'questions':24,'exits':exits,'ungraded_pairs':unverified,'observed_pareto_harms':harms,'different_rejected_full_answers':different_rejections,'delta_strict_factual_complete_pp':(100*np.asarray(delta).mean(0)).tolist() if delta else None,'gpu_saving_percent':saving,'response_saving_percent':latency,'mean_gpu_seconds':g,'mean_response_seconds':l,'calibration_verified':verified,'feasible':bool(verified and saving>=5 and latency>0)})
    choices=[v for v in points if v['feasible']];chosen=min(choices,key=lambda v:v['mean_gpu_seconds']) if choices else None;result={'family':family,'candidates':points,'chosen':chosen,'new_evaluation_answers_generated':False,'target_is_absolute_correctness':False,'scope':'Measured old-calibration control only; do not transfer candidate admissions as correctness labels'};atomic(HERE/'calibration_serving/RESULTS.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
