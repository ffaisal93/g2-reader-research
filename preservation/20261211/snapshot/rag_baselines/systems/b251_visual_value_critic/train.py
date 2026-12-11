"""One-epoch multimodal A/B critic, with original-base public control."""
import argparse,hashlib,os,random,time
import numpy as np
import torch
import torch.distributed as dist
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
from systems.b251_visual_value_critic.data import ROOT,HERE,encoded
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b151_evidence_value_policy.train import probability
from systems.b146_cached_confidence_probe.smoke import choice_ids

def main():
 from systems.b138_state_aware_cascade.runner import Reader
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--kind',choices=['value','adequacy'],required=True);a=p.parse_args()
 rank=int(os.environ.get('SLURM_PROCID','0'));world=int(os.environ.get('SLURM_NTASKS','1'));torch.cuda.set_device(0);torch.manual_seed(251)
 if world>1:dist.init_process_group('nccl',rank=rank,world_size=world)
 rows=read(HERE/'data'/(a.family+'.jsonl'));fit=[r for r in rows if r['split']=='fit'];cal=[r for r in rows if r['split']=='calibration'];reader=Reader(a.family,a.model);core=reader.model
 targets=[n for n,m in core.named_modules() if '.language_model.layers.' in n and isinstance(m,torch.nn.Linear)];assert targets
 model=get_peft_model(core,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,bias='none',target_modules=targets,task_type='CAUSAL_LM'));model.eval();model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});model.enable_input_require_grads();params=[v for v in model.parameters() if v.requires_grad]
 for v in params:v.data=v.data.float()
 assert not any(v.requires_grad and '.visual.' in n for n,v in model.named_parameters())
 counts={label:sum(r['targets'][a.kind]==label for r in fit) for label in ['A','B']};weights={label:len(fit)/(2*counts[label]) for label in counts};opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=0.)
 out=HERE/'training'/a.family/a.kind;adapter=out/'adapter';progress=out/'progress.pt';begin=0;logs=[]
 if progress.exists():
  saved=torch.load(progress,map_location='cpu',weights_only=False);set_peft_model_state_dict(model,saved['adapter']);opt.load_state_dict(saved['optimizer']);begin=saved['step'];logs=saved['logs'];torch.set_rng_state(saved['rng'][rank]['cpu']);torch.cuda.set_rng_state(saved['rng'][rank]['gpu']);del saved
 if rank==0:atomic(out/'CONFIG.json',dict(epoch=1,seed=251,rank=8,alpha=16,learning_rate=5e-5,loss='FIT-class-balanced A/B discriminative CE',class_counts=counts,class_weights=weights,vision_frozen=True,language_targets=targets,maximum_context=16384,public_control=True,no_truncation=True,kind=a.kind,model_family=a.family))
 def evaluate(label):
  for r in cal[rank::world]:
   dest=HERE/'calibration'/a.family/a.kind/label/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')
   if dest.exists():continue
   if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-45:return
   x=encoded(reader,r,a.kind);v=probability(reader,x);atomic(dest,dict(id=r['id'],family=a.family,kind=a.kind,policy=v,target=r['targets'][a.kind],future_answer_and_reference_not_in_forward=True));del x
 with model.disable_adapter():evaluate('public')
 model.train()
 for name,module in model.named_modules():
  if name.endswith('.visual'):module.eval()
 random.Random(251).shuffle(fit);batches=[fit[i:i+world] for i in range(0,len(fit),world)];start=time.perf_counter()
 def checkpoint(step):
  rng=dict(cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state());states=[None]*world
  if world>1:dist.all_gather_object(states,rng)
  else:states=[rng]
  if rank==0:
   temp=progress.with_suffix('.tmp');torch.save(dict(adapter={k:v.detach().cpu() for k,v in get_peft_model_state_dict(model).items()},optimizer=opt.state_dict(),step=step,logs=logs,rng=states),temp);os.replace(temp,progress);atomic(out/'PROGRESS.json',dict(completed_steps=step,total_steps=len(batches)))
  if world>1:dist.barrier()
 for step,batch in enumerate(batches):
  if step<begin:continue
  stop=torch.tensor([int(time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-100)],device='cuda')
  if world>1:dist.all_reduce(stop,op=dist.ReduceOp.MAX)
  if stop.item():checkpoint(step);dist.destroy_process_group() if world>1 else None;return
  r=batch[rank];x=encoded(reader,r,a.kind).to('cuda');opt.zero_grad(set_to_none=True);logits=core(**x,use_cache=False,logits_to_keep=1).logits[0,-1].float();ab=torch.stack([torch.logsumexp(logits[choice_ids(reader.processor.tokenizer,t)],0) for t in ['A','B']]);target=r['targets'][a.kind];loss=torch.nn.functional.cross_entropy(ab[None],torch.tensor([0 if target=='A' else 1],device='cuda'))*weights[target];loss.backward()
  flat=torch.cat([(v.grad if v.grad is not None else torch.zeros_like(v)).reshape(-1) for v in params])
  if world>1:dist.all_reduce(flat)
  flat.div_(world);offset=0
  for v in params:v.grad=flat[offset:offset+v.numel()].view_as(v).clone();offset+=v.numel()
  assert torch.isfinite(flat).all();norm=float(torch.nn.utils.clip_grad_norm_(params,1.));opt.step();logs.append(dict(step=step+1,loss=float(loss.detach()),norm=norm,input_tokens=int(x['input_ids'].shape[1]),elapsed=time.perf_counter()-start));print(str(logs[-1]),flush=True);del x,logits,ab,loss,flat
  if (step+1)%8==0 or step+1==len(batches):checkpoint(step+1)
 if rank==0 and not adapter.exists():model.save_pretrained(adapter,safe_serialization=True);atomic(out/'TRAINING_COMPLETE.json',dict(steps=len(batches),epoch=1,elapsed=time.perf_counter()-start,logs=logs))
 if world>1:dist.barrier()
 model.eval();evaluate('trained')
 if world>1:dist.destroy_process_group()
if __name__=='__main__':main()
