"""Prepare anonymous actual calibration labels and audit measured savings."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from systems.b152_repair_coverage.prepare import ROOT
HERE=ROOT/'experiments/b154_validation_continuation'
from systems.b138_state_aware_cascade.canonical import key
from systems.b138_state_aware_cascade.runner import atomic
KEYS=['correct','factually_correct','complete']
def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');a=p.parse_args();rows=[r for r in map(json.loads,(ROOT/'experiments/b143_clean_adaptive_controller/CLEAN_GENERATION.jsonl').read_text().splitlines()) if r['cascade_split']=='calibration'];rows=sorted(rows,key=lambda r:hashlib.sha256(('b146-native-serving-v1'+r['id']).encode()).hexdigest())[:86];refs={r['question_id']:r for r in map(json.loads,(ROOT/'experiments/b140_broad_coverage_controller/data/diagnostic.jsonl').read_text().splitlines())};base=HERE/'serving_primary';requests={};records={}
 for family in ['q3','q35','gemma4_e4b']:
  records[family]=[]
  for r in rows:
   v=json.loads((HERE/'calibration_serving/timing'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text());records[family].append(v)
   candidates=[v['always_reference']['answer'],v['adaptive']['answer'],v['always_reference'].get('first_answer') or '']
   for text in candidates:
    uid=key(r['id'],text);requests[uid]={'question_id':uid,'question':r['question'],'reference_answer':refs[r['id']]['reference_answer'],'dataset':r['dataset']};atomic(base/'records'/f'{uid}.json',{'id':uid,'answer':text.strip()});dest=base/'judgments'/f'anonymous__{uid}.json';dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
     for folder in ['b147_cached_confidence_adapter/extra_primary/judgments','b146_cached_confidence_probe/primary/judgments','b144_primary_aligned_controller/primary/judgments']:
      old=ROOT/'experiments'/folder/dest.name
      if old.exists():dest.symlink_to(old);break
 ordered=[requests[k] for k in sorted(requests)];(base/'diagnostic.jsonl').write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in ordered));missing=[r['question_id'] for r in ordered if not (base/'judgments'/f"anonymous__{r['question_id']}.json").exists()];atomic(base/'READY.json',{'requests':len(ordered),'missing':missing,'calibration_only':True})
 if missing:print(json.dumps({'missing_primary_grades':len(missing),'requests':len(ordered)}));return
 result={}
 def grade(qid,text):
  j=json.loads((base/'judgments'/f'anonymous__{key(qid,text)}.json').read_text())['judge'];return np.array([int(j[k]) for k in KEYS])
 for family,values in records.items():
  delta=[];harms=[];different_rejections=[]
  for v in values:
   d=grade(v['id'],v['adaptive']['answer'])-grade(v['id'],v['always_reference']['answer']);delta.append(d)
   if (d<0).any():harms.append(v['id'])
   if v['adaptive']['exit_stage']=='full' and v['adaptive']['answer'].strip()!=v['always_reference']['answer'].strip():different_rejections.append(v['id'])
  g=[v['adaptive']['gpu_seconds'] for v in values];bg=[v['always_reference']['gpu_seconds'] for v in values];l=[v['adaptive']['response_seconds'] for v in values];bl=[v['always_reference']['response_seconds'] for v in values];saving=100*(1-np.mean(g)/np.mean(bg));latency=100*(1-np.mean(l)/np.mean(bl));result[family]={'questions':86,'exits':sum(v['adaptive']['exit_stage']=='join' for v in values),'gpu_saving_percent':float(saving),'response_saving_percent':float(latency),'delta_strict_factual_complete_pp':(100*np.array(delta).mean(0)).tolist(),'individual_harms':harms,'different_rejected_full_answers':different_rejections,'feasible':bool((np.asarray(delta).sum(0)>=0).all() and not different_rejections and saving>=5 and latency>0),'classifier_forward_cost_included':True}
 out={'models':result,'all_models_measured_calibration_promising':all(v['feasible'] for v in result.values()),'scope':'Actual old-calibration timing only; untouched confirmation still required','fresh_evaluation_used':False};atomic(HERE/'calibration_serving/RESULTS.json',out);print(json.dumps(out,indent=2))
if __name__=='__main__':main()
