"""Readonly last-query/page attention probes on the existing joint prefill."""
import argparse,hashlib,json,time
import numpy as np
import torch
from systems.b191_joint_first_value.collect import ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
from systems.b139_shared_prefix_controller.run import context
HERE=ROOT/'experiments/b213_same_pass_page_attention'

class Probe:
 def __init__(self,reader):
  self.reader=reader;self.features=[];self.handles=[];self.groups=[];self.layer_names=[]
 def install(self):
  model=self.reader.model
  def top(module,args,kwargs):
   ids=kwargs['input_ids'][0];positions=torch.where(ids==model.config.image_token_id)[0];ends=(torch.where(positions[1:]-positions[:-1]>1)[0]+1).tolist();bounds=[0,*ends,len(positions)];self.groups=[positions[a:b] for a,b in zip(bounds[:-1],bounds[1:])];assert len(self.groups)==5 and all(len(x)>0 for x in self.groups)
  self.handles.append(model.register_forward_pre_hook(top,with_kwargs=True))
  layers=[(name,module) for name,module in model.named_modules() if name.endswith('.self_attn') and hasattr(module,'q_norm') and hasattr(module,'q_proj') and hasattr(module,'k_proj')][-4:];assert len(layers)==4
  for name,module in layers:
   self.layer_names.append(name)
   def hook(m,args,kwargs,output):
    h=kwargs['hidden_states'][:,-1:];dim=m.head_dim
    if self.reader.family=='q35':q=m.q_proj(h).view(1,1,-1,2*dim).chunk(2,-1)[0]
    else:q=m.q_proj(h).view(1,1,-1,dim)
    q=m.q_norm(q).transpose(1,2);cos,sin=kwargs['position_embeddings'];cos=cos[:,-1:].unsqueeze(1);sin=sin[:,-1:].unsqueeze(1);rdim=cos.shape[-1];rot=q[...,:rdim];rest=q[...,rdim:];rotate=torch.cat([-rot[...,rdim//2:],rot[...,:rdim//2]],-1);q=torch.cat([rot*cos+rotate*sin,rest],-1)
    cache=kwargs['past_key_values'];keys=cache.layers[m.layer_idx].keys;keys=keys.repeat_interleave(m.num_key_value_groups,dim=1);weights=torch.softmax(torch.matmul(q.float(),keys.float().transpose(-1,-2))*m.scaling,-1)[0,:,0]
    mass=torch.stack([weights[:,idx].sum(-1) for idx in self.groups],0);peak=torch.stack([weights[:,idx].max(-1).values for idx in self.groups],0);visual=mass.sum(0).clamp_min(1e-12);conditional=mass/visual;entropy=-(conditional*conditional.clamp_min(1e-12).log()).sum(0)
    self.features.append(torch.cat([mass,conditional,peak,visual.expand(5,-1),entropy.expand(5,-1)],-1))
   self.handles.append(module.register_forward_hook(hook,with_kwargs=True))
 def close(self):
  for h in self.handles:h.remove()
  self.handles=[]
 def value(self):
  assert len(self.features)==4
  return torch.cat(self.features,-1).detach().cpu().numpy()

def main():
 from systems.b138_state_aware_cascade.runner import Reader
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);a=p.parse_args();reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
 rows=sorted(read(SOURCE/'splits/calibration/generation.jsonl'),key=lambda r:hashlib.sha256(('same-pass-attention213'+r['id']).encode()).hexdigest())[:8]
 for r in rows[a.shard_index::4]:
  path=HERE/'smoke_v2'/a.family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')
  if path.exists():continue
  user='Question: '+r['question']+'\n\nRetrieved supporting text chunks:\n'+context(r['policy_chunks']);values={};features=None;layers=None
  for phase in ['warmup','measured']:
   for mode in (['normal','probe'] if a.shard_index%2==0 else ['probe','normal']):
    probe=Probe(reader)
    if mode=='probe':probe.install()
    try:v=reader.generate(VISUAL_PRIORITY,user,r['candidate_pages'],cap=1)[0]
    finally:probe.close()
    if mode=='probe':
     transfer=time.perf_counter();features=probe.value();layers=probe.layer_names;v['feature_transfer_seconds']=time.perf_counter()-transfer;v['wall_seconds']+=v['feature_transfer_seconds']
    if phase=='measured':values[mode]=v
  assert features.shape[0]==5 and np.isfinite(features).all();path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path.with_suffix('.npz'),features=features);atomic(path,dict(id=r['id'],family=a.family,values=values,checks=dict(first_token_parity=values['normal']['answer']==values['probe']['answer'],finite_features=bool(np.isfinite(features).all())),feature_shape=list(features.shape),layers=layers,decoder_tokens=1,readonly_no_forward_modifications=True,calibration_only=True,no_extra_model_call_by_probe=True))
  print(json.dumps(dict(id=r['id'],family=a.family,shape=list(features.shape),checks=json.loads(path.read_text())['checks'])),flush=True)
if __name__=='__main__':main()
