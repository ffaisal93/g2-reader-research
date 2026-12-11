"""One solver call: a first-token KEEP pointer or a complete supported edit."""
import time
import torch
from transformers import LogitsProcessorList,StoppingCriteria,StoppingCriteriaList
from systems.b228_fused_keep_edit_solver.evaluate import Decision,decode_answer
from systems.b244_supported_raw_text_editor.data import SYSTEM,user
class KeepStop(StoppingCriteria):
 def __init__(self,decision,keep_id):self.decision=decision;self.keep_id=keep_id
 def __call__(self,input_ids,scores,**kwargs):
  keep=self.decision.prompt_length is not None and input_ids.shape[-1]==self.decision.prompt_length+1 and int(input_ids[0,-1])==self.keep_id
  return torch.full((input_ids.shape[0],),keep,dtype=torch.bool,device=input_ids.device)
class FirstDecision(Decision):
 def __init__(self,ids,threshold):super().__init__(ids,force='policy',threshold=threshold);self.prompt_length=None
 def __call__(self,input_ids,scores):
  if self.first:self.prompt_length=int(input_ids.shape[-1])
  return super().__call__(input_ids,scores)
def generate(reader,row,joint,ground,threshold):
 ids=[reader.processor.tokenizer.encode(v,add_special_tokens=False) for v in ['A','B']];assert all(len(v)==1 for v in ids);ids=[v[0] for v in ids];decision=FirstDecision(ids,threshold);stop=KeepStop(decision,ids[0]);original=reader.model.generate
 def conditional(*args,**kwargs):
  decision.started.record();kwargs['logits_processor']=LogitsProcessorList(list(kwargs.get('logits_processor',[]))+[decision]);kwargs['stopping_criteria']=StoppingCriteriaList(list(kwargs.get('stopping_criteria',[]))+[stop]);return original(*args,**kwargs)
 reader.model.generate=conditional
 try:value=reader.generate(SYSTEM,user(row,dict(joint_answer=joint,stages=dict(ground=dict(answer=ground)))),cap=512)[0]
 finally:reader.model.generate=original
 raw=value['answer'];assert decision.score is not None;keep=decision.score<=threshold
 if keep:assert raw.strip()=='A' and value['output_tokens']==1,('KEEP did not stop on its first token',raw,value['output_tokens']);final=joint
 else:assert raw.startswith('B'),raw;final=decode_answer(raw,joint)
 value.update(policy_score=decision.score,keep=keep,selected_answer=final,keep_first_token_stop=True,decision_within_existing_solver_call=True);return value
