"""Causal allocator-reuse control for externally captured graph constants."""
import argparse,json
import numpy as np
import torch
from systems.b256_graph_evidence_probe.run import GraphChecker,ROOT
from systems.b156_native_source_clean_policy.native import atomic
HERE=ROOT/'experiments/b264_relative_buffer_lifetime'

def one(model,retain):
 checker=GraphChecker(model);doc="In 2019, Pine's revenue was 42 million dollars. Oak's revenue was 31 million dollars.";claims=["Pine's revenue in 2019 was 42 million dollars.","Pine's revenue in 2020 was 42 million dollars.","Pine's revenue in 2019 was 31 million dollars."]
 checker.graph_enabled=False;normal=checker.batch([doc]*3,claims);checker.graph_enabled=True;before=checker.batch([doc]*3,claims);assert np.array_equal(normal,before)
 ptr=checker.relative.data_ptr();shape=tuple(checker.relative.shape);dtype=checker.relative.dtype
 if not retain:checker.relative=None
 poison=[];reused=False
 for _ in range(64):
  v=torch.empty(shape,dtype=dtype,device='cuda');v.zero_();poison.append(v)
  if v.data_ptr()==ptr:reused=True;break
 after=checker.batch([doc]*3,claims);same=np.array_equal(normal,after)
 if retain:assert not reused and same,'Retained graph constant was not stable'
 return dict(relative_storage_retained=retain,allocator_reused_former_relative_address=reused,normal_vs_after_exact=same,max_probability_difference=float(np.max(np.abs(normal-after))),normal=normal.tolist(),after=after.tolist(),initial_graph_exact=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--index',type=int,required=True);a=p.parse_args();old=one(a.model,False);fixed=one(a.model,True);atomic(HERE/'records'/(str(a.index)+'.json'),dict(index=a.index,former_lifetime=old,fixed_lifetime=fixed,synthetic_engineering_control_only=True,no_QA_performance_claim=True));print(json.dumps(dict(index=a.index,old=old['normal_vs_after_exact'],fixed=fixed['normal_vs_after_exact'])),flush=True)
if __name__=='__main__':main()
