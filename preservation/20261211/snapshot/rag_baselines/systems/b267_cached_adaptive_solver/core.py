"""Append a corrective computation to the retained visual/text context."""
import copy
import torch
from systems.b175_cached_value_prompt.core import recurrent_assignment,ab_ids

PROMPT='Use the original retrieved images and source text in this conversation, the question, your current draft, and the targeted visual note below. The note can contain errors. Keep supported complete draft content. Correct a value, binding or missing requested part only when the original sources establish a better answer with matching entity, date, unit and conditions. Do not revise merely because the note differs. Return A alone to keep your draft when no supported improvement is established. Otherwise return B, then a concise fully supported complete corrected answer. Answer every requested part; give no decision explanation or background.\nQuestion: {question}\nTargeted visual note:\n{ground}'

def prepared(reader,state,question,ground,target=None,train=False,copy_cache=True):
 sequence=state['sequence'];length=int(state['cache'].get_seq_length());assert length==sequence.shape[-1]-1;eos=reader.model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
 if int(sequence[0,-1]) in eos:sequence=sequence[:,:-1]
 sentinel='CACHEDCORRECTIONBOUNDARY267';messages=[dict(role='user',content='Question'),dict(role='assistant',content=sentinel),dict(role='user',content=PROMPT.format(question=question,ground=ground))];rendered=reader.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False);suffix=reader.processor.tokenizer.encode(rendered.split(sentinel,1)[1],add_special_tokens=False)
 if target is not None:suffix+=target[:-1]
 full=torch.cat([sequence,torch.tensor([suffix],device=sequence.device)],-1);kwargs={k:v for k,v in state['inputs'].items() if k not in ['input_ids','attention_mask','position_ids','past_key_values']};cache=copy.deepcopy(state['cache']) if copy_cache else state['cache']
 if train and reader.family=='q35':recurrent_assignment(cache)
 for k in ['token_type_ids','mm_token_type_ids']:
  if kwargs.get(k) is not None:
   v=kwargs[k];kwargs[k]=torch.cat([v,torch.zeros((*v.shape[:-1],full.shape[-1]-v.shape[-1]),device=v.device,dtype=v.dtype)],-1)
 kwargs.update(attention_mask=torch.ones_like(full),past_key_values=cache,use_cache=True);positions=reader.model._prepare_position_ids_for_generation(full,dict(kwargs,input_ids=full));x=reader.model.prepare_inputs_for_generation(full,next_sequence_length=full.shape[-1]-length,position_ids=positions,is_first_iteration=False,**kwargs);assert x.get('pixel_values') is None;x['logits_to_keep']=len(target) if target is not None else 1
 return x,full

def target_ids(reader,row):
 a,b=ab_ids(reader)
 if row['action']=='A':return [a]
 eos=reader.model.generation_config.eos_token_id;eos=eos[0] if isinstance(eos,list) else eos;ids=[b]+reader.processor.tokenizer.encode('\n'+row['correction'],add_special_tokens=False)+[eos];assert len(ids)<=512;return ids

def potential_edit(reader,state,question,ground,copy_cache=True,cap=512):
 """Collect the actual B continuation for offline calibration; online A skips it."""
 x,full=prepared(reader,state,question,ground,copy_cache=copy_cache);ids=ab_ids(reader);start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
 with torch.no_grad():out=reader.model(**x,return_dict=True)
 logits=out.logits[0,-1,ids].float();prob=float(torch.softmax(logits,-1)[1]);end.record();torch.cuda.synchronize();query_gpu=start.elapsed_time(end)/1000;cache=out.past_key_values;position=x['position_ids'][...,-1:].clone();sequence=torch.cat([full,torch.tensor([[ids[1]]],device=full.device)],-1);tokens=[];eos=reader.model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos]);del out,x,logits;start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
 with torch.no_grad():
  for _ in range(cap-1):
   position=position+1;kwargs=dict(past_key_values=cache,use_cache=True,attention_mask=torch.ones_like(sequence));prepared_step=reader.model.prepare_inputs_for_generation(sequence,next_sequence_length=1,position_ids=position,is_first_iteration=False,**kwargs);prepared_step['logits_to_keep']=1;assert prepared_step.get('pixel_values') is None;out=reader.model(**prepared_step,return_dict=True);cache=out.past_key_values;token=int(out.logits[0,-1].argmax());tokens.append(token)
   if token in eos:break
   sequence=torch.cat([sequence,torch.tensor([[token]],device=sequence.device)],-1)
 end.record();torch.cuda.synchronize();edit_gpu=start.elapsed_time(end)/1000;answer=reader.processor.tokenizer.decode(tokens,skip_special_tokens=True).strip()
 return dict(probability_B=prob,edit_answer=answer,query_forward_gpu_seconds=query_gpu,edit_generation_gpu_seconds=edit_gpu,decision_and_answer_tokens=1+len(tokens),cap=cap,no_image_reencoding=True,offline_counterfactual_edit_always_generated=True)
