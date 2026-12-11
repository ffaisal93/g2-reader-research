"""Parallel cheap refinement plus calibrated discrete answer preservation."""
import argparse,json,os,time
from multiprocessing.connection import Connection
from systems.b156_native_source_clean_policy.runtime import EarlyPair
from systems.b209_calibrated_page_budget.serve import execute as budget_execute
from systems.b200_instruct_comparison.data import SYSTEM,user
from systems.b191_joint_first_value.collect import ROOT
HERE=ROOT/'experiments/b214_calibrated_discrete_controller'

def worker(a):
 import torch
 from systems.b138_state_aware_cascade.runner import Reader
 conn=Connection(a.worker_fd);reader=Reader(a.family,a.model);conn.send(dict(ready=True,mask=os.environ['HIP_VISIBLE_DEVICES']));ids=[reader.processor.tokenizer.encode(x,add_special_tokens=False) for x in ['A','B']];assert all(len(x)==1 for x in ids);ids=[x[0] for x in ids]
 while True:
  cmd=conn.recv()
  if cmd is None:break
  try:
   if cmd.pop('compare',False):
    tick=time.perf_counter();messages=[dict(role='system',content=SYSTEM),dict(role='user',content=user(cmd['row'],cmd['joint'],cmd['full'],cmd['reverse']))];prompt=reader.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False);x=reader.processor(text=[prompt],return_tensors='pt',truncation=True,max_length=4096).to('cuda');reader.model.model.rope_deltas=None;start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);torch.cuda.synchronize();start.record()
    with torch.inference_mode():logits=reader.model(**x,use_cache=False,logits_to_keep=1).logits[0,-1,ids].float()
    end.record();torch.cuda.synchronize();delta=float(logits[1]-logits[0]);score=-delta if cmd['reverse'] else delta
    result=(dict(answer=str(score),policy_score=score,input_tokens=int(x['input_ids'].shape[-1]),output_tokens=0,max_tokens=0,generation_gpu_seconds=start.elapsed_time(end)/1000,feature_gpu_seconds=0.,wall_seconds=time.perf_counter()-tick,classification_forward_only=True,thinking=False),None,None)
   else:
    cmd.pop('cancellable',None);result=reader.generate(**cmd)
   conn.send(dict(value=result))
  except Exception as e:conn.send(dict(error=repr(e)));raise

class Pair(EarlyPair):
 def __init__(self,family,model,gpus,config):
  self.family=family;self.config=config;super().__init__(family,model,gpus,worker_module=__name__)
 def compare(self,actor,row,joint,full,reverse):self.conns[actor].send(dict(compare=True,row=row,joint=joint,full=full,reverse=reverse))

def execute(pair,row,index,mode):
 if mode!='adaptive':return budget_execute(pair,row,index,mode)
 tick=time.perf_counter();base=budget_execute(pair,row,index,'fused');joint=base['joint_answer'];refined=base['answer'];trace=[];identical=joint.strip()==refined.strip();score=None;choose=False
 if not identical:
  pair.compare(0,row,joint,refined,False);pair.compare(1,row,joint,refined,True);scores=[float(pair.recv(i,'discrete_order_'+str(i),trace)[0]) for i in [0,1]];score=sum(scores)/2;choose=score>pair.config['discrete_threshold']
 base.update(answer=refined if choose else joint,refined_answer=refined,discrete_score=score,choose_refinement=choose,identical_guard=identical,gpu_seconds=base['gpu_seconds']+sum(v['generation_gpu_seconds'] for v in trace),response_seconds=time.perf_counter()-tick,trace=base['trace']+trace,calls_started=3+len(trace),classification_forward_only_calls=len(trace),public_comparator_same_2b_model=True,online_teacher=False)
 return base

def main():
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--worker-fd',type=int,required=True);p.add_argument('--flag-fd',type=int,required=True);worker(p.parse_args())
if __name__=='__main__':main()
