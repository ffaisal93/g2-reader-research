"""Training-only activation offload, retaining parameter storage on its GPU.

Uses the same saved-tensor hook mechanism as torch.autograd.graph.save_on_cpu.
Unlike unrestricted offload, frozen 32B weights and their views are not copied.
Tensor values/dtypes, loss, batches and optimizer updates remain unchanged.
"""
import torch


class ActivationOffload:
 def __init__(self,parameters,minimum_elements=262144,max_bytes_per_device=24*1024**3):
  self.parameters={(p.device.type,p.device.index,p.untyped_storage().data_ptr()) for p in parameters}
  self.minimum_elements=minimum_elements;self.bytes=0;self.tensors=0
  self.max_bytes_per_device=max_bytes_per_device;self.context_bytes={}
 def pack(self,tensor):
  identity=(tensor.device.type,tensor.device.index,tensor.untyped_storage().data_ptr())
  size=tensor.numel()*tensor.element_size();device=tensor.device.index
  if tensor.device.type!='cuda' or not tensor.requires_grad or identity in self.parameters or tensor.numel()<self.minimum_elements or self.context_bytes.get(device,0)+size>self.max_bytes_per_device:
   return tensor.detach()
  host=torch.empty(tensor.size(),dtype=tensor.dtype,layout=tensor.layout,device='cpu',pin_memory=False)
  host.copy_(tensor.detach())
  self.bytes+=size;self.tensors+=1;self.context_bytes[device]=self.context_bytes.get(device,0)+size
  return tensor.device,host
 def unpack(self,packed):
  if isinstance(packed,torch.Tensor):return packed
  device,host=packed
  return host.to(device,non_blocking=False)
 def context(self):
  self.context_bytes={}
  return torch.autograd.graph.saved_tensors_hooks(self.pack,self.unpack)


def validate_training_memory(reader,model,head,rows,batches,begin,prefix,forward,optimizer,parameters,offload,folder,rank,world):
 import gc
 from systems.b349_updated_refine_suite.common import atomic
 path=folder/('MEMORY_PARITY_V3_'+str(rank)+'.json')
 if path.exists():
  if world>1:torch.distributed.barrier()
  return
 cpu_rng=torch.get_rng_state();gpu_rng=torch.cuda.get_rng_state_all()
 control=rows[0];roles=[a for a in control['answers'] if control['supervision_enabled'].get(a)]
 role=min(roles,key=lambda a:len(control['answers'][a]));state=prefix(control)
 target=torch.tensor(control['quality'][role],device='cuda:0',dtype=torch.float32)
 optimizer.zero_grad(set_to_none=True)
 logits=forward(reader,head,state,control['question'],control['answers'][role],training=True)
 expected_logits=logits.detach().cpu();loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,target);loss.backward()
 reference=[p.grad.detach().cpu().clone() if p.grad is not None else None for p in parameters]
 del logits,loss
 optimizer.zero_grad(set_to_none=True)
 with offload.context():
  actual=forward(reader,head,state,control['question'],control['answers'][role],training=True)
  loss=torch.nn.functional.binary_cross_entropy_with_logits(actual,target);loss.backward()
 logit_error=float((actual.detach().cpu()-expected_logits).abs().max());gradient_error=0.
 assert logit_error<1e-6,logit_error
 for parameter,old in zip(parameters,reference):
  assert (parameter.grad is None)==(old is None)
  if old is None:continue
  new=parameter.grad.detach().cpu();delta=float((new-old).abs().max());gradient_error=max(gradient_error,delta)
  assert delta<=1e-6+1e-4*float(old.abs().max()),(delta,float(old.abs().max()))
 del state,actual,loss,reference,target
 optimizer.zero_grad(set_to_none=True);gc.collect()
 for device in range(torch.cuda.device_count()):torch.cuda.reset_peak_memory_stats(device)
 # The previous OOM was at update18 (index17). Test its real contexts/roles
 # without applying an optimizer step or changing the retained checkpoint.
 _,batch=batches[min(17,len(batches)-1)]
 assigned=list(range(rank,len(batch),world));tested=[]
 for position in assigned:
  row=batch[position];state=prefix(row);roles=[a for a in row['answers'] if row['supervision_enabled'].get(a)]
  tested.append(row['id'])
  for role in roles:
   with offload.context():
    value=forward(reader,head,state,row['question'],row['answers'][role],training=True)
    target=torch.tensor(row['quality'][role],device='cuda:0',dtype=torch.float32)
    loss=torch.nn.functional.binary_cross_entropy_with_logits(value,target)/len(roles);loss.backward()
   del value,target,loss
  del state
 assert all(p.grad is None or torch.isfinite(p.grad).all() for p in parameters)
 optimizer.zero_grad(set_to_none=True);gc.collect()
 peaks=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]
 atomic(path,dict(passed=True,rank=rank,checkpoint_step=begin,logit_linf=logit_error,
  gradient_linf=gradient_error,real_previously_failing_batch=tested,peak_allocated_bytes=peaks,
  offloaded_bytes=offload.bytes,offloaded_tensors=offload.tensors,
  no_optimizer_update_during_validation=True,no_dtype_or_sequence_changes=True,
  per_device_offload_budget=offload.max_bytes_per_device,validation_version=3))
 torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state_all(gpu_rng)
 if world>1:torch.distributed.barrier()
