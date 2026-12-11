"""Train LoRA ONLY on the appended decision query, never on the base prefix."""
import argparse,hashlib,os,random,time
import numpy as np
import torch
import torch.distributed as dist
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
from systems.b268_dual_verified_cached_solver.data import HERE,ROOT
from systems.b262_cached_visual_selector.smoke import capture,ab_ids
from systems.b267_cached_adaptive_solver.core import prepared,target_ids,potential_edit
from systems.b156_native_source_clean_policy.native import read,atomic

def forced(reader,row,system,user):
 content=[]
 for page in row['candidate_pages']:content.extend([dict(type='text',text=page['id']+':'),dict(type='image')])
 content.append(dict(type='text',text=user));prompt=reader.processor.apply_chat_template([dict(role='system',content=system),dict(role='user',content=content)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
 x=reader.processor(text=[prompt+row['draft']],images=reader.images(row['candidate_pages']),return_tensors='pt').to('cuda');ids=x['input_ids'];kwargs={k:v for k,v in x.items() if k!='input_ids'};kwargs['use_cache']=True;pos=reader.model._prepare_position_ids_for_generation(ids,dict(kwargs,input_ids=ids));prepared=reader.model.prepare_inputs_for_generation(ids,next_sequence_length=ids.shape[-1],position_ids=pos,is_first_iteration=True,**kwargs);prepared['logits_to_keep']=1
 with torch.no_grad():out=reader.model(**prepared,return_dict=True)
 eos=reader.model.generation_config.eos_token_id;eos=eos[0] if isinstance(eos,list) else eos;sequence=torch.cat([ids,torch.tensor([[eos]],device=ids.device)],-1)
 return dict(sequence=sequence,cache=out.past_key_values,inputs=dict(x))

def main():
 from systems.b138_state_aware_cascade.runner import Reader
 from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
 from systems.b139_shared_prefix_controller.run import context
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--train-only',action='store_true');a=p.parse_args();rank=int(os.environ.get('SLURM_PROCID',0));world=int(os.environ.get('SLURM_NTASKS',1));torch.cuda.set_device(0);torch.manual_seed(262)
 if world>1:dist.init_process_group('nccl',rank=rank,world_size=world)
 rows=read(HERE/'data'/(a.family+'.jsonl'));fit=[r for r in rows if r['split']=='fit'];cal=[r for r in rows if r['split']=='calibration'];reader=Reader(a.family,a.model);core=reader.model;targets=[n for n,m in core.named_modules() if '.language_model.layers.' in n and isinstance(m,torch.nn.Linear)];model=get_peft_model(core,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,bias='none',target_modules=targets,task_type='CAUSAL_LM'));model.eval();params=[v for v in model.parameters() if v.requires_grad]
 for v in params:v.data=v.data.float()
 counts={t:sum(r['action']==t for r in fit) for t in ['A','B']};weights={t:len(fit)/(2*counts[t]) for t in counts};edit_weight=len(fit)/counts['B'];opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=0.);ids=ab_ids(reader);folder=HERE/'training'/a.family;progress=folder/'progress.pt';begin=0;logs=[]
 if progress.exists():
  saved=torch.load(progress,map_location='cpu',weights_only=False);set_peft_model_state_dict(model,saved['adapter']);opt.load_state_dict(saved['optimizer']);begin=saved['step'];logs=saved['logs'];torch.set_rng_state(saved['rng'][rank]['cpu']);torch.cuda.set_rng_state(saved['rng'][rank]['gpu']);del saved
 if rank==0:atomic(folder/'CONFIG.json',dict(natural_fit=sum(not r["intervention"] for r in fit),rank=8,alpha=16,lr=5e-5,epochs=1,seed=262,class_balance=weights,target_modules=targets,prefix_base_adapter_disabled=True,natural_prefix='TRAIN: frozen-base teacher-forced supplied draft history. CAL/runtime: actual greedy512-token prefix, byte-checked against supervised candidate.',intervention_prefix='Frozen-base teacher-forced minimally corrupted draft; TRAIN only.',query_inputs='Retained original visual/text draft cache and ground only. No future refined answer or reference.',generation_loss_normalization=edit_weight,cap=512,query_gradients_only=True,online_teacher=False,calibration_weights_never_updated=True))
 def prefix(r):
  user='Question: '+r['question']+'\n\nRetrieved supporting text chunks:\n'+context(r['policy_chunks'])
  with model.disable_adapter():
   if r['split']=='fit':return forced(reader,r,VISUAL_PRIORITY,user)
   value,state=capture(reader,VISUAL_PRIORITY,user,r['candidate_pages']);assert value['answer']==r['draft'],('Frozen base draft differs from supervised cached candidate',r['id']);return state
 def checkpoint(step):
  rng=dict(cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state());states=[None]*world
  if world>1:dist.all_gather_object(states,rng)
  else:states=[rng]
  if rank==0:
   folder.mkdir(parents=True,exist_ok=True);tmp=progress.with_suffix('.tmp');torch.save(dict(adapter={k:v.detach().cpu() for k,v in get_peft_model_state_dict(model).items()},optimizer=opt.state_dict(),step=step,logs=logs,rng=states),tmp);os.replace(tmp,progress);atomic(folder/'PROGRESS.json',dict(step=step,total_steps=(len(fit)+world-1)//world))
  if world>1:dist.barrier()
 random.Random(262).shuffle(fit);batches=[fit[i:i+world] for i in range(0,len(fit),world)];start=time.perf_counter()
 for step,batch in enumerate(batches):
  if step<begin:continue
  stop=torch.tensor([int(time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-100)],device='cuda')
  if world>1:dist.all_reduce(stop,op=dist.ReduceOp.MAX)
  if stop.item():checkpoint(step);dist.destroy_process_group() if world>1 else None;return
  row=batch[rank%len(batch)];state=prefix(row);opt.zero_grad(set_to_none=True);target=target_ids(reader,row);x,_=prepared(reader,state,row['question'],row['ground'],target=target,train=True);out=core(**x,return_dict=True);logits=out.logits[0].float();assert logits.shape[0]==len(target)
  decision_loss=torch.nn.functional.cross_entropy(logits[0,ids][None],torch.tensor([int(row['action']=='B')],device='cuda'))*weights[row['action']]
  generation_loss=torch.nn.functional.cross_entropy(logits[1:],torch.tensor(target[1:],device='cuda')) if len(target)>1 else decision_loss*0
  loss=(decision_loss+edit_weight*generation_loss)*int(rank<len(batch));loss.backward();flat=torch.cat([(v.grad if v.grad is not None else torch.zeros_like(v)).reshape(-1) for v in params])
  if world>1:dist.all_reduce(flat)
  flat.div_(world);offset=0
  for v in params:v.grad=flat[offset:offset+v.numel()].view_as(v).clone();offset+=v.numel()
  assert torch.isfinite(flat).all();norm=float(torch.nn.utils.clip_grad_norm_(params,1.));opt.step();logs.append(dict(step=step+1,loss=float(loss.detach()),norm=norm,elapsed=time.perf_counter()-start));print(str(logs[-1]),flush=True);del state,x,out,logits,loss,flat,decision_loss,generation_loss
  if (step+1)%4==0 or step+1==len(batches):checkpoint(step+1)
 if rank==0 and not (folder/'TRAINING_COMPLETE.json').exists():model.save_pretrained(folder/'adapter',safe_serialization=True);atomic(folder/'TRAINING_COMPLETE.json',dict(steps=len(batches),epochs=1,logs=logs))
 if world>1:dist.barrier()
 if a.train_only:
  if world>1:dist.destroy_process_group()
  return
 model.eval()
 from systems.b139_shared_prefix_controller.run import answer
 for r in cal[rank::world]:
  paths={mode:HERE/'calibration'/a.family/mode/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json') for mode in ['public','trained']}
  if all(p.exists() for p in paths.values()):continue
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-150:break
  state=prefix(r)
  for mode,path in paths.items():
   if path.exists():continue
   tick=time.perf_counter()
   if mode=='public':
    with model.disable_adapter():value=potential_edit(reader,state,r['question'],r['ground'],cap=512)
   else:value=potential_edit(reader,state,r['question'],r['ground'],cap=512)
   parsed=answer(value['edit_answer']);value.update(id=r['id'],family=a.family,mode=mode,raw_edit_answer=value['edit_answer'],edit_answer=parsed or r['draft'],empty_edit_falls_back_to_draft=not bool(parsed),query_copy_and_edit_wall_seconds=time.perf_counter()-tick,base_draft_exact=True,not_full_serving_measurement=True)
   atomic(path,value)
  del state
 if world>1:dist.destroy_process_group()
if __name__=='__main__':main()
