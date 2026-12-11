"""A one-forward decision over the retained original multimodal context."""
import copy, time
import torch
from systems.b175_cached_value_prompt.core import recurrent_assignment, ab_ids
PROMPT='Decide whether to keep your earlier answer or invoke the existing conservative refinement step using the targeted visual note below. That refinement step will see only the original question, your draft, and this note; it will not receive the original images or source passages. A means keep your draft. B means that refinement is expected to improve the answer without introducing a wrong fact or omitting a requested part. Prefer A if your draft is already supported and complete, the note adds no requested fact, the note conflicts with precise original sources, or the note cannot repair the issue. Use the original retrieved sources in this conversation to assess the note. Return only A or B.\nQuestion: {question}\nTargeted visual note:\n{ground}'

def inputs(reader,state,question,ground,train=False,copy_cache=True):
    sequence=state['sequence'];length=int(state['cache'].get_seq_length());assert length==sequence.shape[-1]-1
    eos=reader.model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
    if int(sequence[0,-1]) in eos:sequence=sequence[:,:-1]
    sentinel='VALUEGATEBOUNDARY271';messages=[dict(role='user',content='Question'),dict(role='assistant',content=sentinel),dict(role='user',content=PROMPT.format(question=question,ground=ground))];rendered=reader.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False);suffix=reader.processor.tokenizer.encode(rendered.split(sentinel,1)[1],add_special_tokens=False);full=torch.cat([sequence,torch.tensor([suffix],device=sequence.device)],-1)
    cache=copy.deepcopy(state['cache']) if copy_cache else state['cache']
    if train and reader.family=='q35':recurrent_assignment(cache)
    kwargs={k:v for k,v in state['inputs'].items() if k not in ['input_ids','attention_mask','position_ids','past_key_values']}
    for k in ['token_type_ids','mm_token_type_ids']:
        if kwargs.get(k) is not None:
            value=kwargs[k];kwargs[k]=torch.cat([value,torch.zeros((*value.shape[:-1],full.shape[-1]-value.shape[-1]),device=value.device,dtype=value.dtype)],-1)
    kwargs.update(attention_mask=torch.ones_like(full),past_key_values=cache,use_cache=True);positions=reader.model._prepare_position_ids_for_generation(full,dict(kwargs,input_ids=full));result=reader.model.prepare_inputs_for_generation(full,next_sequence_length=full.shape[-1]-length,position_ids=positions,is_first_iteration=False,**kwargs);assert result.get('pixel_values') is None;result['logits_to_keep']=1;return result

def score(reader,state,question,ground):
    tick=time.perf_counter();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record();x=inputs(reader,state,question,ground);ids=ab_ids(reader)
    with torch.no_grad():out=reader.model(**x,return_dict=True)
    logits=out.logits[0,-1,ids].float();probability=float(torch.softmax(logits,-1)[1]);end.record();torch.cuda.synchronize()
    return dict(probability_B=probability,gate_gpu_seconds=start.elapsed_time(end)/1000,gate_wall_seconds=time.perf_counter()-tick,new_query_tokens=int(x['input_ids'].shape[-1]),no_image_reencoding=True,no_future_solver_answer_observed=True,cache_copy_and_preparation_included=True,no_answer_rewriting=True)
