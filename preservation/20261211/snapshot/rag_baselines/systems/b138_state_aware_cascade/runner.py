"""Frozen HF draft with same-pass decoder-state capture; no additional generative call."""
import argparse,base64,io,json,math,time,hashlib,os
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText,AutoProcessor
from systems.b17_qwen3vl_quote_ablation.core import image_data_url
from systems.b23_evidence_family_sft.run import SYSTEM as DIRECT
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b138_state_aware_cascade'
MODELS={'q3':'Qwen-Qwen3-VL-2B-Instruct','q35':'Qwen-Qwen3.5-2B','gemma4_e4b':'google-gemma-4-E4B-it'}
def atomic(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');t.replace(p)
class Reader:
 def __init__(self,family,model_path=None):
  self.family=family;path=model_path or str(ROOT.parent/'models'/MODELS[family]);torch.set_num_threads(4)
  self.processor=AutoProcessor.from_pretrained(path,local_files_only=True)
  self.model=AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
  self.events={};matches=[(n,m) for n,m in self.model.named_modules() if n.endswith('language_model.norm')]
  if len(matches)!=1:raise RuntimeError('Expected one final language norm: '+str([n for n,_ in matches]))
  self.norm=matches[0][1];self.norm_name=matches[0][0]
 def images(self,pages):
  return [Image.open(io.BytesIO(base64.b64decode(image_data_url(Path(p['path']),1003520).split(',',1)[1]))).convert('RGB') for p in pages]
 def generate(self,system,user,pages=None,cap=256,features=False,cancel_event=None):
  start=time.perf_counter();images=self.images(pages) if pages else []
  content=[]
  for p in pages or []:content.extend([{'type':'text','text':p['id']+':'},{'type':'image'}])
  content.append({'type':'text','text':user});messages=[{'role':'system','content':system},{'role':'user','content':content}]
  prompt=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
  inputs=self.processor(text=[prompt],images=images if images else None,return_tensors='pt').to('cuda')
  state={}
  def hook(module,args,output):
   t=(output[0] if isinstance(output,tuple) else output)[:,-1,:].detach().float()
   if 'prompt' not in state:state['prompt']=t.clone();state['total']=torch.zeros_like(t);state['steps']=0
   else:state['total'].add_(t);state['steps']+=1
   state['last']=t.clone()
  handle=self.norm.register_forward_hook(hook) if features else None
  gpu_start=torch.cuda.Event(enable_timing=True);gpu_end=torch.cuda.Event(enable_timing=True);gpu_start.record()
  extra={}
  if cancel_event is not None:
   from transformers import StoppingCriteria,StoppingCriteriaList
   class Cancelled(StoppingCriteria):
    def __call__(self,input_ids,scores,**kwargs):return torch.full((input_ids.shape[0],),bool(cancel_event.is_set()),dtype=torch.bool,device=input_ids.device)
   extra['stopping_criteria']=StoppingCriteriaList([Cancelled()])
  try:
   with torch.inference_mode():
    out=self.model.generate(**inputs,max_new_tokens=cap,do_sample=False,num_beams=1,return_dict_in_generate=True,output_logits=features,use_cache=True,**extra)
  finally:
   if handle is not None:handle.remove()
  gpu_end.record();torch.cuda.synchronize();generation_seconds=gpu_start.elapsed_time(gpu_end)/1000
  prompt_length=inputs['input_ids'].shape[-1];ids=out.sequences[0,prompt_length:];answer=self.processor.tokenizer.decode(ids,skip_special_tokens=True).strip();stats=None;hidden=None;feature_start=time.perf_counter()
  feature_gpu_seconds=0.
  if features:
   feature_gpu_start=torch.cuda.Event(enable_timing=True);feature_gpu_end=torch.cuda.Event(enable_timing=True);feature_gpu_start.record()
   with torch.inference_mode():
    eos=self.model.generation_config.eos_token_id;eos_set=set(eos if isinstance(eos,list) else [eos]);count=next((i for i,v in enumerate(ids.tolist()) if v in eos_set),len(ids));count=max(1,count)
    scores=torch.stack(out.logits[:count],dim=0).squeeze(1).float();logp=torch.log_softmax(scores,dim=-1);chosen=logp.gather(1,ids[:count,None]).squeeze(1);entropy=torch.special.entr(logp.exp()).sum(dim=-1)
    q=torch.tensor([0.,.05,.1,.25,.5,.75,.9,.95,1.],device='cuda');unc=torch.cat([chosen.mean()[None],chosen.std(unbiased=False)[None],torch.quantile(chosen,q),entropy.mean()[None],entropy.std(unbiased=False)[None],torch.quantile(entropy,q)]).cpu().numpy()
    hidden=torch.cat([state['prompt'],state['last'],state['total']/max(state['steps'],1)],dim=-1).squeeze(0).cpu().numpy()
    stats=unc.tolist()+[float(len(ids)),float(len(ids)>=cap),float(prompt_length)]
   feature_gpu_end.record();torch.cuda.synchronize();feature_gpu_seconds=feature_gpu_start.elapsed_time(feature_gpu_end)/1000
  value={'answer':answer,'family':self.family,'input_tokens':int(prompt_length),'output_tokens':int(len(ids)),'max_tokens':cap,'generation_gpu_seconds':generation_seconds,'feature_gpu_seconds':feature_gpu_seconds,'feature_seconds':time.perf_counter()-feature_start,'wall_seconds':time.perf_counter()-start,'state_norm':self.norm_name,'same_pass_features':features,'thinking':False,'reference_used_by_generation':False}
  del out,inputs
  return value,hidden,stats

def main():
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model');p.add_argument('--index',type=int,default=0);p.add_argument('--smoke',action='store_true');a=p.parse_args()
 rows=[json.loads(l) for l in (ROOT/'experiments/b137_adaptive_solver_pilot/data/questions.jsonl').open()];row=rows[a.index]
 reader=Reader(a.family,a.model);v,hidden,unc=reader.generate(DIRECT,'Question: '+row['question'],row['candidate_pages'],256,True)
 assert hidden.ndim==1 and np.isfinite(hidden).all() and np.isfinite(unc).all() and v['answer']
 v.update({'id':row['id'],'hidden_dimension':len(hidden),'uncertainty_features':unc,'smoke_only':True});dest=EXP/'smoke'/f'{a.family}_{a.index}.json';atomic(dest,v);np.savez_compressed(dest.with_suffix('.npz'),hidden=hidden,uncertainty=np.array(unc))
 print(json.dumps(v),flush=True)
if __name__=='__main__':main()
