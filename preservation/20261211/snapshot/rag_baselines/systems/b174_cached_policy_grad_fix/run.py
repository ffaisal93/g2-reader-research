"""New FIT cases: classification-space cache checks and tiny policy-gradient feasibility.

No policy training or QA performance claim. Compare identical policy-token
contexts with/without cache reuse, verify image encoding is not repeated, and
check that the subsequent base draft is unchanged. The64-token draft cap is
only for cache mechanics, not the512-token QA experiments.
"""
import argparse,copy,functools,hashlib,json,os,random,time
import numpy as np
from systems.b160_answer_first_pilot.run import reserve,answer_first,ROOT
from systems.b139_shared_prefix_controller.run import reader_prompt,GENERIC_QA_PROMPT,context,DIRECT
from systems.b156_native_source_clean_policy.native import atomic
HERE=ROOT/'experiments/b174_cached_policy_grad_fix'
ACTION='Would further evidence-based refinement improve the answer? Reply A to continue or B to return the draft.'
LAYOUT=[('q35','text'),('q35','visual')]*4
GENERATION_ONLY={'max_new_tokens','do_sample','num_beams','return_dict_in_generate','output_logits','use_cache','stopping_criteria'}

def capture(reader,system,user,pages):
    original=reader.model.generate;state={}
    @functools.wraps(original)
    def wrapped(*args,**kwargs):
        out=original(*args,**kwargs)
        state.update(sequence=out.sequences.detach(),cache=out.past_key_values,
            inputs={k:v for k,v in kwargs.items() if k not in GENERATION_ONLY})
        return out
    reader.model.generate=wrapped
    try:value=reader.generate(system,user,pages=pages,cap=64)[0]
    finally:reader.model.generate=original
    assert state['cache'] is not None
    return value,state

def tail(reader,system,user,pages):
    content=[]
    for p in pages or []:content.extend([dict(type='text',text=p['id']+':'),dict(type='image')])
    content.append(dict(type='text',text=user));sentinel='ROUTEPROBESENTINELF99'
    messages=[dict(role='system',content=system),dict(role='user',content=content),
        dict(role='assistant',content=[dict(type='text',text=sentinel)]),
        dict(role='user',content=[dict(type='text',text=ACTION)])]
    value=reader.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    assert value.count(sentinel)==1
    return reader.processor.tokenizer.encode(value.split(sentinel,1)[1],add_special_tokens=False)

def main():
    import torch
    from systems.b138_state_aware_cascade.runner import Reader,MODELS
    p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True);p.add_argument('--model-root',required=True);a=p.parse_args()
    family,modality=LAYOUT[a.index];reader=Reader(family,str(__import__('pathlib').Path(a.model_root)/MODELS[family]))
    reader.model.requires_grad_(False)
    ids=[reader.processor.tokenizer.encode(t,add_special_tokens=False) for t in ['A','B']];assert all(len(v)==1 for v in ids);abids=[v[0] for v in ids]
    pool=reserve();old_ids={next(r for r in pool if r['stratum']==s)['id'] for s in sorted({r['stratum'] for r in pool})}
    rows=[sorted([r for r in pool if r['stratum']==s and r['id'] not in old_ids],key=lambda r:hashlib.sha256(('cache-grad-v1'+r['id']).encode()).hexdigest())[0] for s in sorted({r['stratum'] for r in pool})]
    hooks=[];encodes=[0]
    seen=set()
    for obj in [reader.model,getattr(reader.model,'model',None),reader.model.base_model]:
        if obj is None or id(obj) in seen or not hasattr(obj,'get_image_features'):continue
        seen.add(id(obj));old=obj.get_image_features;had='get_image_features' in obj.__dict__
        def counted(*args,_old=old,**kwargs):encodes[0]+=1;return _old(*args,**kwargs)
        counted=functools.wraps(old)(counted)
        setattr(obj,'get_image_features',counted);hooks.append((obj,old,had))
    try:
        for row in rows:
            dest=HERE/'records'/family/modality/(str(a.index)+'_'+hashlib.sha256(row['id'].encode()).hexdigest()+'.json')
            if dest.exists():continue
            pages=row['candidate_pages'] if modality=='visual' else None
            system=DIRECT if pages else ''
            user='Question: '+row['question'] if pages else answer_first(reader_prompt(row['question'],GENERIC_QA_PROMPT,'text',context(row['policy_chunks'])))
            count=encodes[0];draft,state=capture(reader,system,user,pages)
            assert not pages or encodes[0]>count,'Image hook did not observe the draft image encoder'
            sequence=state['sequence'];cache_length=int(state['cache'].get_seq_length());assert cache_length==sequence.shape[-1]-1,(cache_length,sequence.shape)
            eos=reader.model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
            if int(sequence[0,-1]) in eos:sequence=sequence[:,:-1]
            suffix=tail(reader,system,user,pages);full=torch.cat([sequence,torch.tensor([suffix],device=sequence.device)],dim=-1)
            new_tokens=full.shape[-1]-cache_length;assert 0<new_tokens<256,new_tokens
            original_inputs=state['inputs'];old_length=original_inputs['input_ids'].shape[-1]
            rope_objects=[]
            for obj in [getattr(reader.model,'model',None)]:
                if obj is not None and hasattr(obj,'rope_deltas'):
                    v=getattr(obj,'rope_deltas');rope_objects.append((obj,v.detach().clone() if isinstance(v,torch.Tensor) else v))
            def forward(cached):
                # Diagnostic cache copies reset warmup state. A real one-shot
                # policy query would mutate the retained cache without copying.
                cache=copy.deepcopy(state['cache']) if cached else None
                torch.cuda.synchronize();tick=time.perf_counter();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
                kwargs={k:v for k,v in original_inputs.items() if k not in ['input_ids','attention_mask','position_ids','past_key_values']}
                for k in ['token_type_ids','mm_token_type_ids']:
                    if k in kwargs and kwargs[k] is not None:
                        v=kwargs[k];assert v.shape[-1]==old_length
                        kwargs[k]=torch.cat([v,torch.zeros((*v.shape[:-1],full.shape[-1]-old_length),device=v.device,dtype=v.dtype)],dim=-1)
                kwargs.update(attention_mask=torch.ones_like(full),past_key_values=cache,use_cache=True)
                if cached:
                    for obj,v in rope_objects:setattr(obj,'rope_deltas',v.clone() if isinstance(v,torch.Tensor) else v)
                pos=reader.model._prepare_position_ids_for_generation(full,dict(kwargs,input_ids=full))
                inputs=reader.model.prepare_inputs_for_generation(full,next_sequence_length=new_tokens if cached else full.shape[-1],
                    position_ids=pos,is_first_iteration=not cached,**kwargs)
                inputs['logits_to_keep']=1;before=encodes[0]
                with torch.inference_mode():
                    out=reader.model(**inputs,return_dict=True);ab=out.logits[0,-1,abids].float();prob=torch.softmax(ab,dim=-1)
                    ab_cpu=ab.cpu().tolist();prob_cpu=prob.cpu().tolist()
                end.record();torch.cuda.synchronize();seconds=start.elapsed_time(end)/1000;wall=time.perf_counter()-tick
                repeated=encodes[0]-before
                if cached:assert repeated==0,'Cached policy query re-encoded the image'
                elif pages:assert repeated>0,'Fresh full context did not exercise the same image input'
                record=dict(gpu_seconds=seconds,response_seconds=wall,forward_tokens=int(inputs['input_ids'].shape[-1]),
                    image_encoder_calls=repeated,AB_logits=ab_cpu,AB_probability=prob_cpu)
                logits=out.logits[0,-1].float().cpu().numpy();del out,cache
                return record,logits
            def gradient_smoke():
                # Only the last16 policy-suffix embeddings are differentiable.
                # No optimizer step and no actual route label is used here.
                cache=copy.deepcopy(state['cache'])
                # Training-only clone: recurrent state assignment must not mutate
                # the initial state saved by autograd. Production cache unchanged.
                import types
                def update_recurrent(self,recurrent_states,layer_idx,state_idx=0,**kwargs):
                    layer=self.layers[layer_idx]
                    assert layer.is_recurrent_states_initialized[state_idx]
                    layer.recurrent_states[state_idx]=recurrent_states
                    return recurrent_states
                cache.update_recurrent_state=types.MethodType(update_recurrent,cache)
                kwargs={k:v for k,v in original_inputs.items() if k not in ['input_ids','attention_mask','position_ids','past_key_values']}
                for k in ['token_type_ids','mm_token_type_ids']:
                    if k in kwargs and kwargs[k] is not None:
                        v=kwargs[k];kwargs[k]=torch.cat([v,torch.zeros((*v.shape[:-1],full.shape[-1]-old_length),device=v.device,dtype=v.dtype)],dim=-1)
                kwargs.update(attention_mask=torch.ones_like(full),past_key_values=cache,use_cache=True)
                for obj,v in rope_objects:setattr(obj,'rope_deltas',v.clone() if isinstance(v,torch.Tensor) else v)
                pos=reader.model._prepare_position_ids_for_generation(full,dict(kwargs,input_ids=full))
                inputs=reader.model.prepare_inputs_for_generation(full,next_sequence_length=new_tokens,position_ids=pos,is_first_iteration=False,**kwargs)
                new_ids=inputs['input_ids'];embeds=reader.model.get_input_embeddings()(new_ids).detach();k=min(16,embeds.shape[1])
                delta=torch.nn.Parameter(torch.zeros((1,k,embeds.shape[-1]),device=embeds.device,dtype=torch.float32))
                scale=embeds.float().square().mean().sqrt().detach()
                inputs['input_ids']=None;inputs['inputs_embeds']=torch.cat([embeds[:,:-k],embeds[:,-k:]+(scale*delta).to(embeds.dtype)],dim=1)
                language=reader.model.model.language_model
                if getattr(language,'hidden_size_per_layer_input',0):
                    inputs['per_layer_inputs']=language.get_per_layer_inputs(new_ids,None).detach()
                inputs['logits_to_keep']=1;before=encodes[0]
                with torch.enable_grad():
                    out=reader.model(**inputs,return_dict=True);logits=out.logits[0,-1].float()
                    zero_prob=torch.softmax(logits[abids],dim=-1).detach().cpu().numpy()
                    zero_difference=float(np.max(np.abs(zero_prob-np.asarray(answers['cached']['AB_probability']))))
                    assert zero_difference<=.05,zero_difference
                    target=abids[int(torch.argmin(logits[abids]))]
                    loss=torch.nn.functional.cross_entropy(logits[None],torch.tensor([target],device=logits.device));loss.backward()
                grad=delta.grad;assert grad is not None and torch.isfinite(grad).all() and float(grad.norm())>0
                assert all(p.grad is None for p in reader.model.parameters()),'Base reader received gradients'
                assert encodes[0]==before,'Policy backward smoke re-encoded the image'
                return dict(works=True,zero_delta_AB_probability_difference=zero_difference,training_only_cache_assignment=True,loss=float(loss.detach()),gradient_norm=float(grad.norm()),trainable_parameters=delta.numel(),base_parameter_gradients=0,optimizer_steps=0,synthetic_gradient_target_only=True)
            for mode in [True,False]:forward(mode)
            order=[True,False];random.Random('cache-policy-v1'+row['id']+modality).shuffle(order);answers={};vectors={}
            for mode in order:answers['cached' if mode else 'full'],vectors[mode]=forward(mode)
            finite=np.isfinite(vectors[True])&np.isfinite(vectors[False]);x,y=vectors[True][finite],vectors[False][finite]
            cosine=float(np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)))
            diff=float(np.max(np.abs(np.asarray(answers['cached']['AB_logits'])-np.asarray(answers['full']['AB_logits']))))
            try:gradient=gradient_smoke()
            except Exception as error:gradient=dict(works=False,error=repr(error),optimizer_steps=0)
            replay=reader.generate(system,user,pages=pages,cap=64)[0]
            value=dict(id=row['id'],family=family,modality=modality,worker=a.index,draft=draft,probe=answers,
                cached_full_logit_cosine=cosine,AB_max_logit_difference=diff,
                AB_choice_matches=int(np.argmax(answers['cached']['AB_logits']))==int(np.argmax(answers['full']['AB_logits'])),
                draft_after_probe_exact_parity=replay['answer']==draft['answer'],
                cache_class=type(state['cache']).__name__,cache_tokens=cache_length,new_policy_tokens=new_tokens,
                no_policy_training=True,fit_only=True,confirmation_used=False,online_teacher=False,
                diagnostic_cache_copy_and_full_logit_export_excluded=True,
                scope='Cache mechanics and policy-forward overhead only;64-token drafts, no quality or full-system success claim.')
            value['original_raw_logit_guard_passed']=bool(cosine>.999 and diff<.25)
            value['AB_probability_max_difference']=float(np.max(np.abs(np.asarray(answers['cached']['AB_probability'])-np.asarray(answers['full']['AB_probability']))))
            value['gradient_smoke']=gradient
            value['mechanics_qualified']=bool(cosine>.999 and value['AB_probability_max_difference']<=.05 and value['AB_choice_matches'] and value['draft_after_probe_exact_parity'])
            value['trainability_qualified']=value['mechanics_qualified'] and gradient['works']
            atomic(dest,value);print(json.dumps(dict(family=family,modality=modality,id=row['id'],qualified=value['mechanics_qualified'])),flush=True)
            del state
    finally:
        for obj,old,had in hooks:
            if had:setattr(obj,'get_image_features',old)
            else:delattr(obj,'get_image_features')

if __name__=='__main__':main()
