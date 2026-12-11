"""FIT32 downstream check after the eight-question task-adherence probe."""
import argparse,hashlib,json,os,time
from systems.b234_tail_location_instruction.run import ROOT,HERE,SOURCE,IDS_SYSTEM,TAIL,OLD
from systems.b233_tolerant_location_action.run import parse
from systems.b139_shared_prefix_controller.run import PROMPTS,BASE_SYSTEM,answer
from systems.b156_native_source_clean_policy.native import read,atomic

def main():
 from systems.b138_state_aware_cascade.runner import Reader
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();ids={json.loads(p.read_text())['id'] for p in (ROOT/'experiments/b183_joint_cheap_control/records'/a.family).glob('*.json')};rows=[r for r in read(SOURCE/'splits/fit/generation.jsonl') if r['id'] in ids];reader=None
 for row in sorted(rows,key=lambda r:r['id'])[a.shard_index::a.num_shards]:
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-90:return
  name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'qa_records'/a.family/name
  if dest.exists():continue
  old=json.loads((OLD/'records'/a.family/name).read_text());micro=HERE/'records'/a.family/name
  if micro.exists():location=json.loads(micro.read_text())['tail']
  else:
   if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
   location=reader.generate(IDS_SYSTEM,'Original question: '+row['question']+'\nEvidence request: '+row['question']+'\n\n'+TAIL,row['candidate_pages'],192)[0]
  selected=parse(location['answer'],[p['id'] for p in row['candidate_pages']]) or [p['id'] for p in row['candidate_pages']];r=dict(id=row['id'],family=a.family,selected_pages=selected,location=location,joint_answer=old['joint_answer'],focused_answer=old['focused_answer'],parser_control=old['arms']['parser_only']['answer'],ids_control=old['arms']['ids_only']['answer'],training_only=True,confirmation_used=False)
  for arm in ['ids_only','parser_only']:
   if set(selected)==set(old['arms'][arm]['selected_pages']):r.update(answer=old['arms'][arm]['answer'],exact_ground_solver_reuse=True,reused_from=arm);break
  if 'answer' not in r:
   if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
   ground=reader.generate(PROMPTS['ground'],'Question: '+row['question'],[p for p in row['candidate_pages'] if p['id'] in selected],320)[0];solver=reader.generate(BASE_SYSTEM,'Original question:\n'+row['question']+'\n\nDirect answer draft from images and supporting text:\n'+old['joint_answer']+'\n\nGrounded visual evidence note:\n'+ground['answer'],cap=512)[0];r.update(answer=answer(solver['answer']).strip() or old['joint_answer'],ground=ground,solver=solver)
  atomic(dest,r);print(json.dumps(dict(id=row['id'],family=a.family,complete=True)),flush=True)
if __name__=='__main__':main()
