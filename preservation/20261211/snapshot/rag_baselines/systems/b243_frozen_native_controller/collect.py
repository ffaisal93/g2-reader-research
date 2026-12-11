"""Frozen-policy fresh collection. No fresh grade is read by this program."""
import argparse,hashlib,json,os,time
import torch
from systems.b240_common_candidate_policy.run import ROOT,PROFILES
from systems.b200_instruct_comparison.data import SYSTEM,user
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b139_shared_prefix_controller.run import PROMPTS,BASE_SYSTEM,answer,parse_page_ids
from systems.b234_tail_location_instruction.run import IDS_SYSTEM,TAIL
from systems.b233_tolerant_location_action.run import parse
HERE=ROOT/'experiments/b243_frozen_native_controller';SOURCE=ROOT/'experiments/b197_fresh_native_reserve'
def main():
 from systems.b138_state_aware_cascade.runner import Reader
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=40);a=p.parse_args();freeze=json.loads((HERE/'FROZEN.json').read_text());cfg=freeze['families'][a.family];profile=cfg['profile'];threshold=cfg['threshold'];assert profile in PROFILES;reader=None
 rows=sorted(read(SOURCE/'splits/confirmation/generation.jsonl'),key=lambda r:r['id'])[a.shard_index::a.num_shards]
 for row in rows:
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-85:return
  name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'records'/a.family/name
  if dest.exists():continue
  control=json.loads((ROOT/'experiments/b235_sealed_fresh_controls/sealed_controls'/a.family/name).read_text());assert control['complete'];joint=control['joint_answer'];r=dict(id=row['id'],family=a.family,source_group_id=row['source_group_id'],joint_answer=joint,profile=profile,threshold=threshold,freeze_sha256=hashlib.sha256((HERE/'FROZEN.json').read_bytes()).hexdigest(),fresh_quality_feedback_used=False)
  if threshold=='always_draft':r.update(answer=joint,choose_refinement=False,compiled_unused_refinement=True);atomic(dest,r);continue
  if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
  if profile=='fixed_scope':selected=[p['id'] for p in row['candidate_pages'][:cfg['pages']]]
  else:
   sys=IDS_SYSTEM if profile=='compact_focus' else PROMPTS['locate'];text='Original question: '+row['question']+'\nEvidence request: '+row['question']+ ('\n\n'+TAIL if profile=='compact_focus' else '');location=reader.generate(sys,text,row['candidate_pages'],192)[0];r['location']=location;parser=parse if profile=='compact_focus' else parse_page_ids;selected=parser(location['answer'],[p['id'] for p in row['candidate_pages']]) or [p['id'] for p in row['candidate_pages']]
  r['selected_pages']=selected
  if set(selected)==set(control['selected_pages']):ground=control['stages']['ground'];solver=control['stages']['solve'];candidate=control['reference_answer'];r['exact_ground_solver_input_reuse']=True
  else:
   ground=reader.generate(PROMPTS['ground'],'Question: '+row['question'],[p for p in row['candidate_pages'] if p['id'] in selected],320)[0];solver=reader.generate(BASE_SYSTEM,'Original question:\n'+row['question']+'\n\nDirect answer draft from images and supporting text:\n'+joint+'\n\nGrounded visual evidence note:\n'+ground['answer'],cap=512)[0];candidate=answer(solver['answer']).strip() or joint
  r.update(ground=ground,solver=solver,candidate_answer=candidate);same=joint.strip()==candidate.strip();r['identical_guard']=same
  if same or threshold=='always_candidate':choose=not same;score=None
  else:
   ids=[reader.processor.tokenizer.encode(v,add_special_tokens=False) for v in ['A','B']];assert all(len(v)==1 for v in ids);ids=[v[0] for v in ids];scores=[];orders=[]
   for reverse in [False,True]:
    prompt=reader.processor.apply_chat_template([dict(role='system',content=SYSTEM),dict(role='user',content=user(row,joint,candidate,reverse))],tokenize=False,add_generation_prompt=True,enable_thinking=False);x=reader.processor(text=[prompt],return_tensors='pt').to('cuda');length=int(x['input_ids'].shape[-1]);assert length<=8192;reader.model.model.rope_deltas=None
    with torch.inference_mode():logits=reader.model(**x,use_cache=False,logits_to_keep=1).logits[0,-1,ids].float()
    delta=float(logits[1]-logits[0]);scores.append(-delta if reverse else delta);orders.append(dict(reverse=reverse,logits=logits.tolist(),tokens=length,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest()))
   score=sum(scores)/2;choose=score>threshold;r['comparison_orders']=orders
  r.update(answer=candidate if choose else joint,choose_refinement=choose,comparison_score=score,complete=True,online_teacher=False,collection_timings_not_actual_parallel_cost=True);atomic(dest,r);print(json.dumps(dict(id=row['id'],family=a.family,complete=True)),flush=True)
if __name__=='__main__':main()
