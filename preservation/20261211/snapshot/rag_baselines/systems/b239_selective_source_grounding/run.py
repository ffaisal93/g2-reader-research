"""CAL component replay of a FIT-trained, same-prefill source filter."""
import argparse,hashlib,json,os,time
import numpy as np
from systems.b236_tolerant_location_calibration.run import ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b139_shared_prefix_controller.run import PROMPTS,BASE_SYSTEM,answer
HERE=ROOT/'experiments/b239_selective_source_grounding';FALLBACK=ROOT/'experiments/b236_tolerant_location_calibration'
def main():
 from systems.b138_state_aware_cascade.runner import Reader
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();cfg=json.loads((HERE/'CONFIG.json').read_text())['families'][a.family]
 with np.load(ROOT/'experiments/b238_prefill_source_filter'/a.family/'CAL.npz') as z:predictions={str(q):(mask,score) for q,mask,score in zip(z['ids'],z['selected_mask'],z['confidence'])}
 reader=None
 for row in sorted(read(SOURCE/'splits/calibration/generation.jsonl'),key=lambda r:r['id'])[a.shard_index::a.num_shards]:
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-85:return
  name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'records'/a.family/name
  if dest.exists():continue
  old=json.loads((FALLBACK/'records'/a.family/name).read_text());mask,confidence=predictions[row['id']];use=float(confidence)>=cfg['threshold'];selected=[p['id'] for p,b in zip(row['candidate_pages'],mask) if b] if use else old['arms']['parser_only']['selected_pages'];assert selected
  r=dict(id=row['id'],family=a.family,source_group_id=row['source_group_id'],selected_pages=selected,source_filter_used=use,source_confidence=float(confidence),joint_answer=old['joint_answer'],focused_answer=old['focused_answer'],fallback_answer=old['arms']['parser_only']['answer'],calibration_only=True,confirmation_used=False,ground_truth_source_not_used_by_decision=True,decisions_replayed_from_cached_prefill_features_not_teacher_answers=True,actual_runtime_cost_not_measured=True)
  if set(selected)==set(old['arms']['parser_only']['selected_pages']):r.update(answer=old['arms']['parser_only']['answer'],exact_g_s_reuse=True)
  else:
   original=json.loads((ROOT/'experiments/b194_joint_reuse_value/states/calibration'/a.family/name).read_text())
   if set(selected)==set(original['selected_pages']):r.update(answer=original['reference_answer'].strip() or original['joint_answer'],exact_g_s_reuse=True)
   else:
    if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
    ground=reader.generate(PROMPTS['ground'],'Question: '+row['question'],[p for p in row['candidate_pages'] if p['id'] in selected],320)[0];solver=reader.generate(BASE_SYSTEM,'Original question:\n'+row['question']+'\n\nDirect answer draft from images and supporting text:\n'+old['joint_answer']+'\n\nGrounded visual evidence note:\n'+ground['answer'],cap=512)[0];r.update(answer=answer(solver['answer']).strip() or old['joint_answer'],ground=ground,solver=solver)
  r["answer"]=r["answer"].strip() or r["joint_answer"]
  atomic(dest,r);print(json.dumps(dict(id=row['id'],family=a.family,source_filter_used=use)),flush=True)
if __name__=='__main__':main()
