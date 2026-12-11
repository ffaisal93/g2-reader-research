"""Frozen read-only source-state extraction after the predeclared role fit."""
import argparse,hashlib,json,os,time
import numpy as np
import torch
from peft import PeftModel
from systems.b309_all_expert_source_critic.data import HERE,DATA,ARMS
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
from systems.b292_trained_source_critic.core import score
from systems.b278_pointwise_source_choice.run import prefix_only
from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
from systems.b139_shared_prefix_controller.run import context

def loaded(reader,model,head,family,rank=0,world=8):
 rows=read(HERE/'inputs'/(family+'.jsonl'));assert len(rows)==432;folder=HERE/'training'/family;adapter_sha=hashlib.sha256((folder/'adapter/adapter_model.safetensors').read_bytes()).hexdigest();head_sha=hashlib.sha256((folder/'quality_head.pt').read_bytes()).hexdigest();preflight=False
 control=rows[0];cstem=hashlib.sha256(control['id'].encode()).hexdigest();cm=json.loads((DATA/'features'/family/(cstem+'.json')).read_text());cz=np.load(DATA/'features'/family/(cstem+'.npz'));captured_preflight={}
 def prehook(module,inputs):captured_preflight['h']=inputs[0].detach().float().cpu().numpy().copy()
 prehandle=head.register_forward_pre_hook(prehook)
 try:
  with model.disable_adapter():
   _,cstate=prefix_only(reader,VISUAL_PRIORITY,'Question: '+control['question']+'\n\nRetrieved supporting text chunks:\n'+context(control['policy_chunks']),control['candidate_pages']);score(reader,head,cstate,control['question'],control['answers']['joint'])
  assert np.array_equal(captured_preflight['h'],cz['frozen'][cm['arm_indices']['joint']]),'Base source preflight differs';preflight=True;del cstate
 finally:prehandle.remove()
 for row in rows[rank::world]:
  stem=hashlib.sha256(row['id'].encode()).hexdigest();dest=HERE/'features'/family/(stem+'.json');identity=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()
  if dest.exists():
   old=json.loads(dest.read_text());assert old['input_sha256']==identity and old['adapter_sha256']==adapter_sha and old['head_sha256']==head_sha;continue
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-55:return
  with model.disable_adapter():_,state=prefix_only(reader,VISUAL_PRIORITY,'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']),row['candidate_pages'])
  answers=dict(row['answers']);answer_origin=None
  if any(a not in answers for a in ARMS):
   answer_origin=ROOT/'experiments/b298_expanded_source_calibration/records'/family/(stem+'.json');full=json.loads(answer_origin.read_text());assert full['complete'] and full['input_sha256']==identity and all(full['answers'][a]==text for a,text in answers.items());answers=full['answers']
  texts=[];indices={}
  for a in ARMS:
   answer=answers[a]
   if answer not in texts:texts.append(answer)
   indices[a]=texts.index(answer)
  captured={};adapted=[];probabilities=[]
  def hook(module,inputs):captured['h']=inputs[0].detach().float().cpu().numpy().copy()
  handle=head.register_forward_pre_hook(hook)
  try:
   for answer in texts:
    v=score(reader,head,state,row['question'],answer);adapted.append(captured['h']);probabilities.append(v['quality_probabilities'])
   if not preflight:
    op=DATA/'features'/family/(stem+'.json')
    if op.exists():
     om=json.loads(op.read_text());assert om['input_sha256']==identity;oz=np.load(op.with_suffix('.npz'));assert hashlib.sha256(op.with_suffix('.npz').read_bytes()).hexdigest()==om['feature_file_sha256']
     with model.disable_adapter():score(reader,head,state,row['question'],texts[0])
     assert np.array_equal(captured['h'],oz['frozen'][om['arm_indices']['joint']]),'Base source state changed after critic-only training';preflight=True
  finally:handle.remove();del state
  # Reuse immutable base states where present. Extra CAL states live in B298.
  op=DATA/'features'/family/(stem+'.json')
  if op.exists():
   om=json.loads(op.read_text());oz=np.load(op.with_suffix('.npz'));assert om['unique_answers']==texts;frozen=oz['frozen']
  else:
   ep=ROOT/'experiments/b298_expanded_source_calibration/records'/family/(stem+'.json');em=json.loads(ep.read_text());ez=np.load(ep.with_suffix('.npz'));assert hashlib.sha256(ep.with_suffix('.npz').read_bytes()).hexdigest()==em['feature_file_sha256'];frozen=ez['frozen']
   assert em['unique_answers']==texts and em['arm_indices']==indices
  adapted=np.asarray(adapted);assert adapted.shape==frozen.shape and np.isfinite(adapted).all();dest.parent.mkdir(parents=True,exist_ok=True)
  with dest.with_suffix('.npz.tmp').open('wb') as stream:np.savez(stream,adapted=adapted,frozen=frozen)
  dest.with_suffix('.npz.tmp').replace(dest.with_suffix('.npz'));atomic(dest,dict(id=row['id'],family=family,input_sha256=identity,adapter_sha256=adapter_sha,head_sha256=head_sha,unique_answers=texts,arm_indices=indices,old_probabilities=probabilities,feature_file_sha256=hashlib.sha256(dest.with_suffix('.npz').read_bytes()).hexdigest(),all_weights_frozen=True,no_new_qa_generation=True,not_serving_cost=True,base_frozen_state_reused=True,candidate_answers_sha256=hashlib.sha256(json.dumps(answers,sort_keys=True).encode()).hexdigest(),candidate_answer_origin=str(answer_origin) if answer_origin else None));print(json.dumps(dict(family=family,id=row['id'],features=True)),flush=True)

def main():
 from systems.b138_state_aware_cascade.runner import Reader
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();folder=HERE/'training'/a.family;assert (folder/'TRAINING_COMPLETE.json').exists();reader=Reader(a.family,a.model);model=PeftModel.from_pretrained(reader.model,str(folder/'adapter'),is_trainable=False).eval();model.requires_grad_(False);head=torch.nn.Linear(int(reader.norm.weight.shape[0]),3,device='cuda',dtype=torch.float32);head.load_state_dict(torch.load(folder/'quality_head.pt',map_location='cuda',weights_only=True));head.eval().requires_grad_(False);loaded(reader,model,head,a.family,a.shard_index,a.num_shards)
if __name__=='__main__':main()
