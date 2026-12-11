"""Shared public visual readers with an optional solver-only LoRA and KEEP exit."""
import argparse,contextlib,os,time
from multiprocessing.connection import Connection,wait
from systems.b156_native_source_clean_policy.runtime import EarlyPair
from systems.b243_frozen_native_controller.runtime import reference
from systems.b139_shared_prefix_controller.run import PROMPTS,context,parse_page_ids
from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
from systems.b156_native_source_clean_policy.native import retrieve_chunks

def worker(a):
 from systems.b138_state_aware_cascade.runner import Reader
 from systems.b244_supported_raw_text_editor.policy import generate
 from peft import PeftModel
 reader=Reader(a.family,a.model)
 if a.adapter:reader.model=PeftModel.from_pretrained(reader.model,a.adapter,local_files_only=True).eval()
 conn=Connection(a.worker_fd);conn.send(dict(ready=True,mask=os.environ['HIP_VISIBLE_DEVICES']))
 while True:
  cmd=conn.recv()
  if cmd is None:break
  try:
   if cmd.pop('edit_solver',False):
    value=generate(reader,cmd['row'],cmd['joint'],cmd['ground'],cmd['threshold']);result=(value,None,None)
   else:
    cmd.pop('cancellable',None)
    with (reader.model.disable_adapter() if a.adapter else contextlib.nullcontext()):result=reader.generate(**cmd)
   conn.send(dict(value=result))
  except Exception as e:conn.send(dict(error=repr(e)));raise
class Pair(EarlyPair):
 def __init__(self,family,model,gpus,config):
  self.family=family;self.config=config;super().__init__(family,model,gpus,adapter=config.get('adapter'),worker_module=__name__)
 def solve(self,row,joint,ground):
  t=self.config['threshold'];t=float('-inf') if t=='always_edit' else float('inf') if t=='always_keep' else float(t);self.conns[0].send(dict(edit_solver=True,row=row,joint=joint,ground=ground,threshold=t))
def execute(pair,row,index,mode):
 if mode=='reference':return reference(pair,row,index,'always_full')
 start=time.perf_counter();chunks=index.retrieve(row['question']);scoped=retrieve_chunks(index,row['question'],{p['document_id'] for p in row['candidate_pages']});assert chunks==row['original_chunks'] and scoped==row['policy_chunks'];trace=[];q=row['question'];pair.send(0,VISUAL_PRIORITY,'Question: '+q+'\n\nRetrieved supporting text chunks:\n'+context(scoped),row['candidate_pages'],512);profile=pair.config['profile']
 if profile=='fixed_scope':pair.send(1,PROMPTS['ground'],'Question: '+q,row['candidate_pages'][:pair.config['pages']],320);running={0:'joint',1:'ground'}
 else:
  assert profile=='identity_focus';pair.send(1,PROMPTS['locate'],'Original question: '+q+'\nEvidence request: '+q,row['candidate_pages'],192);running={0:'joint',1:'locate'}
 done={}
 while running:
  ready=wait([pair.conns[i] for i in running])
  for actor in list(running):
   if pair.conns[actor] not in ready:continue
   stage=running.pop(actor);done[stage]=pair.recv(actor,stage,trace)[0]
   if stage=='locate':
    ids=parse_page_ids(done[stage],[p['id'] for p in row['candidate_pages']]) or [p['id'] for p in row['candidate_pages']];pair.send(1,PROMPTS['ground'],'Question: '+q,[p for p in row['candidate_pages'] if p['id'] in ids],320);running[1]='ground'
 pair.solve(row,done['joint'],done['ground']);raw=pair.recv(0,'supported_keep_edit',trace)[0];v=trace[-1]
 return dict(answer=v['selected_answer'],joint_answer=done['joint'],ground=done['ground'],raw_solver=raw,keep=v['keep'],comparison_score=v['policy_score'],trace=trace,calls_started=len(trace),gpu_seconds=sum(t['generation_gpu_seconds']+t.get('feature_gpu_seconds',0.) for t in trace),response_seconds=time.perf_counter()-start,extra_comparator_calls=0,online_teacher=False,solver_only_adapter=bool(pair.config.get('adapter')))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--adapter',default='');p.add_argument('--worker-fd',type=int,required=True);p.add_argument('--flag-fd',type=int,required=True);worker(p.parse_args())
