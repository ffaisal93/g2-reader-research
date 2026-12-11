"""Technical feasibility only: query-LoRA over a frozen real visual-draft cache."""
import argparse,copy,functools,hashlib,json,time
from pathlib import Path
import torch
from peft import LoraConfig,get_peft_model
from systems.b173_cached_policy_grad_smoke.run import GENERATION_ONLY
from systems.b175_cached_value_prompt.core import recurrent_assignment,ab_ids
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b260_observed_candidate_selection.features import ROOT,SOURCE,BANK
HERE=ROOT/'experiments/b262_cached_visual_selector'

def capture(reader,system,user,pages):
 original=reader.model.generate;state={}
 @functools.wraps(original)
 def wrapped(*args,**kwargs):
  out=original(*args,**kwargs);state.update(sequence=out.sequences.detach(),cache=out.past_key_values,inputs={k:v for k,v in kwargs.items() if k not in GENERATION_ONLY});return out
 reader.model.generate=wrapped
 try:value=reader.generate(system,user,pages=pages,cap=512)[0]
 finally:reader.model.generate=original
 return value,state

def inputs(reader,state,question,ground,alternative,train=False):
 sequence=state['sequence'];length=int(state['cache'].get_seq_length());assert length==sequence.shape[-1]-1
 eos=reader.model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
 if int(sequence[0,-1]) in eos:sequence=sequence[:,:-1]
 sentinel='SELECTORPREFIXBOUNDARY262';query='Choose which observed answer is better supported by the retrieved evidence and completely answers the question. A means keep your previous draft. B means choose the alternative below. Do not prefer an answer merely because it is longer or newer. Return only A or B.\nQuestion: '+question+'\nObserved visual grounding note:\n'+ground+'\nAlternative answer:\n'+alternative
 messages=[dict(role='user',content='Question'),dict(role='assistant',content=sentinel),dict(role='user',content=query)]
 rendered=reader.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False);suffix=reader.processor.tokenizer.encode(rendered.split(sentinel,1)[1],add_special_tokens=False);full=torch.cat([sequence,torch.tensor([suffix],device=sequence.device)],-1);new=full.shape[-1]-length;assert 0<new<2048
 cache=copy.deepcopy(state['cache'])
 if train and reader.family=='q35':recurrent_assignment(cache)
 kwargs={k:v for k,v in state['inputs'].items() if k not in ['input_ids','attention_mask','position_ids','past_key_values']}
 for k in ['token_type_ids','mm_token_type_ids']:
  if kwargs.get(k) is not None:
   v=kwargs[k];kwargs[k]=torch.cat([v,torch.zeros((*v.shape[:-1],full.shape[-1]-v.shape[-1]),device=v.device,dtype=v.dtype)],-1)
 kwargs.update(attention_mask=torch.ones_like(full),past_key_values=cache,use_cache=True)
 pos=reader.model._prepare_position_ids_for_generation(full,dict(kwargs,input_ids=full));x=reader.model.prepare_inputs_for_generation(full,next_sequence_length=new,position_ids=pos,is_first_iteration=False,**kwargs)
 assert not any(x.get(k) is not None for k in ['pixel_values','pixel_values_videos']),'Query re-encodes images'
 x['logits_to_keep']=1
 return x

def main():
 from systems.b138_state_aware_cascade.runner import Reader,MODELS
 from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
 from systems.b139_shared_prefix_controller.run import context
 p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True);p.add_argument('--model-root',required=True);a=p.parse_args();family=['q3','q35'][a.index//4];index=a.index%4
 rows=sorted(read(SOURCE/'splits/fit/generation.jsonl'),key=lambda r:hashlib.sha256(('cache-query262'+r['id']).encode()).hexdigest());row=rows[index];dest=HERE/'records'/family/(row['id']+'.json')
 if dest.exists():return
 reader=Reader(family,str(Path(a.model_root)/MODELS[family]));user='Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']);pages=row['candidate_pages'];original,state=capture(reader,VISUAL_PRIORITY,user,pages);old=json.loads((BANK/'states/fit'/family/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json')).read_text());targets=[n for n,m in reader.model.named_modules() if '.language_model.layers.' in n and isinstance(m,torch.nn.Linear)];peft=get_peft_model(reader.model,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,bias='none',target_modules=targets,task_type='CAUSAL_LM'));peft.eval();params=[v for v in peft.parameters() if v.requires_grad]
 for v in params:v.data=v.data.float()
 ids=ab_ids(reader);outputs={}
 for tag in ['disabled','zero_adapter']:
  x=inputs(reader,state,row['question'],old['stages']['ground']['answer'],old['reference_answer']);torch.cuda.synchronize();tick=time.perf_counter();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
  if tag=='disabled':
   with peft.disable_adapter(),torch.no_grad():logits=reader.model(**x,return_dict=True).logits[0,-1,ids].float()
  else:
   with torch.no_grad():logits=reader.model(**x,return_dict=True).logits[0,-1,ids].float()
  end.record();torch.cuda.synchronize();outputs[tag]=dict(logits=logits.cpu().tolist(),probability=torch.softmax(logits,-1).cpu().tolist(),forward_gpu_seconds=start.elapsed_time(end)/1000,wall_seconds=time.perf_counter()-tick,query_tokens=int(x['input_ids'].shape[-1]));del x,logits
 assert outputs['disabled']['logits']==outputs['zero_adapter']['logits'],'Zero adapter changed logits'
 x=inputs(reader,state,row['question'],old['stages']['ground']['answer'],old['reference_answer'],train=True);logits=reader.model(**x,return_dict=True).logits[0,-1,ids].float();target=int(logits.argmin());loss=torch.nn.functional.cross_entropy(logits[None],torch.tensor([target],device='cuda'));loss.backward();norm=sum(float(v.grad.float().square().sum()) for v in params if v.grad is not None)**.5;assert norm>0 and all(torch.isfinite(v.grad).all() for v in params if v.grad is not None);assert all(v.grad is None for v in peft.parameters() if not v.requires_grad)
 del x,logits,loss,state
 with peft.disable_adapter():replay=reader.generate(VISUAL_PRIORITY,user,pages=pages,cap=512)[0]
 assert replay['answer']==original['answer'],'Prefix changed after no-update query gradient'
 atomic(dest,dict(id=row['id'],family=family,technical_smoke_only=True,quality_claim=False,fit_only=True,base_draft_cap=512,base_draft_byte_exact_after_query=True,base_prefix_adapter_disabled=True,zero_adapter_logits_exact=True,query_image_inputs_absent=True,gradient_norm=norm,optimizer_steps=0,trainable_parameters=sum(v.numel() for v in params),outputs=outputs,timing_excludes_cache_copy_and_is_not_end_to_end=True))
 print(json.dumps(dict(id=row['id'],family=family,complete=True)),flush=True)
if __name__=='__main__':main()
