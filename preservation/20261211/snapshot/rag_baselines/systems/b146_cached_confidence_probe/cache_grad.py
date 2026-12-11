"""Training-only functional replacements for recurrent cache writes.

The stock cache preserves tensor addresses for inference/CUDA graphs. A
backward pass through a new suffix must instead retain the frozen old state.
No installed library or inference implementation is changed.
"""
import types
import torch
def recurrent(self,value,state_idx=0,**kwargs):
    if not self.is_recurrent_states_initialized[state_idx]:self.lazy_initialization(recurrent_states=value,state_idx=state_idx)
    self.recurrent_states[state_idx]=value
    return value
def convolution(self,value,state_idx=0,conv_kernel_size=None,**kwargs):
    if not self.is_conv_states_initialized[state_idx]:self.lazy_initialization(conv_states=value,state_idx=state_idx,conv_kernel_size=conv_kernel_size)
    if not self.has_previous_state[state_idx]:
        full=value;self.has_previous_state[state_idx]=True
        if not self.record_past and full.shape[-1]<self.conv_kernel_size[state_idx]:full=torch.nn.functional.pad(full,(self.conv_kernel_size[state_idx]-full.shape[-1],0),value=0)
    else:full=torch.cat([self.conv_states[state_idx],value],dim=-1)
    self.conv_states[state_idx]=full[...,-self.conv_kernel_size[state_idx]:] if not self.record_past else full
    return full
def functional_recurrent_cache(cache):
    count=0
    for layer in cache.layers:
        if hasattr(layer,'recurrent_states') and hasattr(layer,'conv_states'):
            layer.update_recurrent_state=types.MethodType(recurrent,layer);layer.update_conv_state=types.MethodType(convolution,layer);count+=1
    return count
