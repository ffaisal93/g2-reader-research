"""Replay the same one-token operators; no fusion, precision or weight changes."""
import types
import torch
class Proxy:
 def __init__(self,idx,conv,recurrent):
  self.idx=idx;self.layers=[None]*(idx+1);self.layers[idx]=types.SimpleNamespace(conv_states={0:conv},recurrent_states={0:recurrent},record_past=False)
 def has_previous_state(self,layer_idx,state_idx=0):return True
 def update_recurrent_state(self,value,layer_idx,state_idx=0,**kwargs):
  assert layer_idx==self.idx and state_idx==0;self.layers[layer_idx].recurrent_states[0].copy_(value);return self.layers[layer_idx].recurrent_states[0]
 def update_conv_state(self,*args,**kwargs):raise RuntimeError('Unexpected non-singleton convolution path in graph.')
class MLP:
 def __init__(self,module):self.original=module.forward;self.entries={};self.captures=0;self.replays=0
 def forward(self,hidden_states,*args,**kwargs):
  x=hidden_states
  if x.ndim!=3 or x.shape[1]!=1 or x.shape[0]!=1 or args or kwargs:return self.original(x,*args,**kwargs)
  key=(x.shape,x.dtype,x.device)
  if key not in self.entries:
   static=torch.empty_like(x);stream=torch.cuda.Stream();current=torch.cuda.current_stream();stream.wait_stream(current)
   with torch.cuda.stream(stream):
    static.copy_(x)
    for _ in range(3):self.original(static)
   current.wait_stream(stream);g=torch.cuda.CUDAGraph()
   with torch.cuda.graph(g,stream=stream,capture_error_mode='thread_local'):out=self.original(static)
   current.wait_stream(stream);self.entries[key]=(static,g,out);self.captures+=1
  static,g,out=self.entries[key];static.copy_(x);g.replay();self.replays+=1;return out
class Delta:
 def __init__(self,module):self.module=module;self.original=module.forward;self.entries={};self.captures=0;self.replays=0;self.fallbacks=0
 def forward(self,hidden_states,cache_params=None,attention_mask=None,**kwargs):
  x=hidden_states;idx=self.module.layer_idx
  if x.ndim!=3 or x.shape[0]!=1 or x.shape[1]!=1 or cache_params is None or attention_mask is not None or not cache_params.has_previous_state(idx,state_idx=0) or cache_params.layers[idx].record_past or any(isinstance(v,torch.Tensor) for v in kwargs.values()):
   self.fallbacks+=1;return self.original(hidden_states,cache_params=cache_params,attention_mask=attention_mask,**kwargs)
  layer=cache_params.layers[idx];conv=layer.conv_states[0];rec=layer.recurrent_states[0];key=(x.shape,x.dtype,x.device,tuple(sorted((k,str(v)) for k,v in kwargs.items())))
  if key not in self.entries:
   static=torch.empty_like(x);proxy=Proxy(idx,conv.clone(),rec.clone());sconv=proxy.layers[idx].conv_states[0];srec=proxy.layers[idx].recurrent_states[0];stream=torch.cuda.Stream();current=torch.cuda.current_stream();stream.wait_stream(current)
   with torch.cuda.stream(stream):
    static.copy_(x)
    for _ in range(3):self.original(static,cache_params=proxy,attention_mask=None,**kwargs)
   current.wait_stream(stream);sconv.copy_(conv);srec.copy_(rec);stream.wait_stream(current);g=torch.cuda.CUDAGraph()
   with torch.cuda.graph(g,stream=stream,capture_error_mode='thread_local'):out=self.original(static,cache_params=proxy,attention_mask=None,**kwargs)
   current.wait_stream(stream);self.entries[key]=(static,g,out,sconv,srec);self.captures+=1
  static,g,out,sconv,srec=self.entries[key]
  if conv.data_ptr()!=sconv.data_ptr():sconv.copy_(conv)
  if rec.data_ptr()!=srec.data_ptr():srec.copy_(rec)
  static.copy_(x);g.replay();layer.conv_states[0]=sconv;layer.recurrent_states[0]=srec;self.replays+=1;return out
class Manager:
 def __init__(self,model):
  self.targets=[]
  for name,module in model.named_modules():
   if '.language_model.layers.' not in name:continue
   kind=MLP if name.endswith('.mlp') else Delta if name.endswith('.linear_attn') else None
   if kind:
    wrapper=kind(module);self.targets.append((name,module,wrapper))
  assert self.targets
 def enable(self,value):
  for name,module,wrapper in self.targets:module.forward=wrapper.forward if value else wrapper.original
 def stats(self):return {name:dict(captures=w.captures,replays=w.replays,fallbacks=getattr(w,'fallbacks',0),kind=type(w).__name__) for name,m,w in self.targets}
