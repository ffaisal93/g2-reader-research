"""Actual two-replica execution of frozen profile and optional candidate choice."""
import argparse,time
from multiprocessing.connection import Connection,wait
from systems.b214_calibrated_discrete_controller.runtime import Pair as BasePair
from systems.b194_joint_reuse_value.runtime import execute as reference
from systems.b209_calibrated_page_budget.serve import execute as fixed
from systems.b139_shared_prefix_controller.run import PROMPTS,BASE_SYSTEM,context,answer,parse_page_ids
from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
from systems.b234_tail_location_instruction.run import IDS_SYSTEM,TAIL
from systems.b233_tolerant_location_action.run import parse
from systems.b156_native_source_clean_policy.native import retrieve_chunks
from systems.b200_instruct_comparison.data import SYSTEM,user

def worker(a):
 import torch,os
 from systems.b138_state_aware_cascade.runner import Reader
 conn=Connection(a.worker_fd);reader=Reader(a.family,a.model);conn.send(dict(ready=True,mask=os.environ['HIP_VISIBLE_DEVICES']));ids=[reader.processor.tokenizer.encode(x,add_special_tokens=False) for x in ['A','B']];assert all(len(x)==1 for x in ids);ids=[x[0] for x in ids]
 while True:
  cmd=conn.recv()
  if cmd is None:break
  try:
   if cmd.pop('compare',False):
    tick=time.perf_counter();prompt=reader.processor.apply_chat_template([dict(role='system',content=SYSTEM),dict(role='user',content=user(cmd['row'],cmd['joint'],cmd['full'],cmd['reverse']))],tokenize=False,add_generation_prompt=True,enable_thinking=False);x=reader.processor(text=[prompt],return_tensors='pt').to('cuda');assert x['input_ids'].shape[-1]<=8192;reader.model.model.rope_deltas=None;start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);torch.cuda.synchronize();start.record()
    with torch.inference_mode():logits=reader.model(**x,use_cache=False,logits_to_keep=1).logits[0,-1,ids].float()
    end.record();torch.cuda.synchronize();delta=float(logits[1]-logits[0]);score=-delta if cmd['reverse'] else delta;result=(dict(answer=str(score),policy_score=score,input_tokens=int(x['input_ids'].shape[-1]),output_tokens=0,max_tokens=0,generation_gpu_seconds=start.elapsed_time(end)/1000,feature_gpu_seconds=0.,wall_seconds=time.perf_counter()-tick,classification_forward_only=True,thinking=False),None,None)
   else:cmd.pop('cancellable',None);result=reader.generate(**cmd)
   conn.send(dict(value=result))
  except Exception as e:conn.send(dict(error=repr(e)));raise
class Pair(BasePair):
 def __init__(self,family,model,gpus,config):
  from systems.b156_native_source_clean_policy.runtime import EarlyPair
  self.family=family;self.config=config;EarlyPair.__init__(self,family,model,gpus,worker_module=__name__)
def execute(pair,row,index,mode):
 if mode=='reference':return reference(pair,row,index,'always_full')
 if mode=='joint' or pair.config['threshold']=='always_draft':return reference(pair,row,index,'always_joint')
 tick=time.perf_counter();profile=pair.config['profile'];threshold=pair.config['threshold']
 if profile=='fixed_scope':base=fixed(pair,row,index,'fused');trace=base['trace'];joint=base['joint_answer'];candidate=base['answer']
 else:
  chunks=index.retrieve(row['question']);scoped=retrieve_chunks(index,row['question'],{p['document_id'] for p in row['candidate_pages']});assert chunks==row['original_chunks'] and scoped==row['policy_chunks'];trace=[];q=row['question'];pair.send(0,VISUAL_PRIORITY,'Question: '+q+'\n\nRetrieved supporting text chunks:\n'+context(scoped),row['candidate_pages'],512);pair.send(1,IDS_SYSTEM if profile=='compact_focus' else PROMPTS['locate'],'Original question: '+q+'\nEvidence request: '+q+ ('\n\n'+TAIL if profile=='compact_focus' else ''),row['candidate_pages'],192);running={0:'joint',1:'locate'};done={}
  while running:
   ready=wait([pair.conns[i] for i in running])
   for i in list(running):
    if pair.conns[i] not in ready:continue
    stage=running.pop(i);done[stage]=pair.recv(i,stage,trace)[0]
    if stage=='locate':
     parser=parse if profile=='compact_focus' else parse_page_ids;ids=parser(done[stage],[p['id'] for p in row['candidate_pages']]) or [p['id'] for p in row['candidate_pages']];pair.send(1,PROMPTS['ground'],'Question: '+q,[p for p in row['candidate_pages'] if p['id'] in ids],320);running[1]='ground'
  joint=done['joint'];pair.send(0,BASE_SYSTEM,'Original question:\n'+q+'\n\nDirect answer draft from images and supporting text:\n'+joint+'\n\nGrounded visual evidence note:\n'+done['ground'],cap=512);raw=pair.recv(0,'solve',trace)[0];candidate=answer(raw).strip() or joint
 same=joint.strip()==candidate.strip();score=None;choose=not same and threshold=='always_candidate'
 if not same and isinstance(threshold,(int,float)):
  pair.compare(0,row,joint,candidate,False);pair.compare(1,row,joint,candidate,True);score=sum(float(pair.recv(i,'candidate_order_'+str(i),trace)[0]) for i in [0,1])/2;choose=score>threshold
 return dict(answer=candidate if choose else joint,joint_answer=joint,candidate_answer=candidate,choose_refinement=choose,comparison_score=score,identical_guard=same,trace=trace,calls_started=len(trace),gpu_seconds=sum(v['generation_gpu_seconds']+v.get('feature_gpu_seconds',0.) for v in trace),response_seconds=time.perf_counter()-tick,online_teacher=False,profile=profile)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--worker-fd',type=int,required=True);p.add_argument('--flag-fd',type=int,required=True);worker(p.parse_args())
