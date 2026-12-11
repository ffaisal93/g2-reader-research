"""CAL128: identical compact LOCATE contract for both public backbones."""
import argparse,hashlib,json,os,time
from systems.b234_tail_location_instruction.run import ROOT,SOURCE,IDS_SYSTEM,TAIL
from systems.b233_tolerant_location_action.run import parse
from systems.b139_shared_prefix_controller.run import PROMPTS,BASE_SYSTEM,answer
from systems.b156_native_source_clean_policy.native import read,atomic
HERE=ROOT/'experiments/b242_compact_location_calibration'
def main():
 from systems.b138_state_aware_cascade.runner import Reader
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();reader=None
 for row in sorted(read(SOURCE/'splits/calibration/generation.jsonl'),key=lambda r:r['id'])[a.shard_index::a.num_shards]:
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-85:return
  name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'records'/a.family/name
  if dest.exists():continue
  fallback=json.loads((ROOT/'experiments/b236_tolerant_location_calibration/records'/a.family/name).read_text());original=json.loads((ROOT/'experiments/b194_joint_reuse_value/states/calibration'/a.family/name).read_text());identity=json.loads((ROOT/'experiments/b223_identity_search_calibration/records'/a.family/name).read_text())
  if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
  location=reader.generate(IDS_SYSTEM,'Original question: '+row['question']+'\nEvidence request: '+row['question']+'\n\n'+TAIL,row['candidate_pages'],192)[0];selected=parse(location['answer'],[p['id'] for p in row['candidate_pages']]) or [p['id'] for p in row['candidate_pages']];r=dict(id=row['id'],family=a.family,selected_pages=selected,location=location,joint_answer=original['joint_answer'],focused_answer=original['reference_answer'],identity_answer=identity['arms']['direct_locate']['answer'],parser_control=fallback['arms']['parser_only']['answer'],calibration_only=True,confirmation_used=False)
  if set(selected)==set(fallback['arms']['parser_only']['selected_pages']):r.update(answer=fallback['arms']['parser_only']['answer'],exact_g_s_reuse=True)
  elif set(selected)==set(identity['selected_pages']):r.update(answer=identity['arms']['direct_locate']['answer'],exact_g_s_reuse=True)
  elif set(selected)==set(original['selected_pages']):r.update(answer=original['reference_answer'],exact_g_s_reuse=True)
  else:
   ground=reader.generate(PROMPTS['ground'],'Question: '+row['question'],[p for p in row['candidate_pages'] if p['id'] in selected],320)[0];solver=reader.generate(BASE_SYSTEM,'Original question:\n'+row['question']+'\n\nDirect answer draft from images and supporting text:\n'+original['joint_answer']+'\n\nGrounded visual evidence note:\n'+ground['answer'],cap=512)[0];r.update(answer=answer(solver['answer']),ground=ground,solver=solver)
  r['answer']=r['answer'].strip() or r['joint_answer'];atomic(dest,r);print(json.dumps(dict(id=row['id'],family=a.family,complete=True)),flush=True)
if __name__=='__main__':main()
