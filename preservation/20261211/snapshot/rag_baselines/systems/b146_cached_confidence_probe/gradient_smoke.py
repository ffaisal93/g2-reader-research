"""Functional cached-suffix LoRA backward test; no correctness training or saved weights."""
import argparse,copy,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from peft import LoraConfig,get_peft_model
from systems.b138_state_aware_cascade.runner import Reader,ROOT,DIRECT,atomic
from systems.b146_cached_confidence_probe.reader import CHECK
from systems.b146_cached_confidence_probe import smoke as helper
HERE=ROOT/'experiments/b146_cached_confidence_probe'

def regular_cache(obj,memo=None,counts=None):
    if memo is None:memo={}
    if counts is None:counts=[0]
    if id(obj) in memo:return memo[id(obj)]
    if isinstance(obj,torch.Tensor):
        value=obj.detach().clone();assert not value.is_inference();memo[id(obj)]=value;counts[0]+=1;return value
    if isinstance(obj,(str,int,float,bool,type(None),torch.dtype,torch.device,type)) or callable(obj):return obj
    if isinstance(obj,dict):
        value={};memo[id(obj)]=value;value.update({k:regular_cache(v,memo,counts) for k,v in obj.items()});return value
    if isinstance(obj,list):
        value=[];memo[id(obj)]=value;value.extend(regular_cache(v,memo,counts) for v in obj);return value
    if isinstance(obj,tuple):
        value=tuple(regular_cache(v,memo,counts) for v in obj);memo[id(obj)]=value;return value
    if hasattr(obj,'__dict__'):
        value=copy.copy(obj);memo[id(obj)]=value
        for k,v in vars(obj).items():setattr(value,k,regular_cache(v,memo,counts))
        return value
    return obj

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--case-index',type=int,required=True);p.add_argument('--functional-recurrent-cache',action='store_true');a=p.parse_args();rows=[r for r in map(json.loads,(ROOT/'experiments/b143_clean_adaptive_controller/CLEAN_GENERATION.jsonl').read_text().splitlines()) if r['cascade_split']=='fit'];rows=sorted(rows,key=lambda r:hashlib.sha256(('gradient-functional-only-v1'+r['id']).encode()).hexdigest());r=rows[a.case_index];dest=HERE/('gradient_smoke_functional_cache' if a.functional_recurrent_cache else 'gradient_smoke')/a.family/(str(a.case_index)+'.json');start=time.perf_counter();info={'id':r['id'],'family':a.family,'scope':'one functional gradient step on FIT data; arbitrary opposite-logit label, not correctness supervision','weights_saved_or_reused':False,'reading_checkpoint_files_modified':False}
    try:
        reader=Reader(a.family,a.model);captured={};original=reader.model.generate
        def capture(*args,**kwargs):
            out=original(*args,**kwargs);captured.update(out=out,kwargs=kwargs);return out
        reader.model.generate=capture
        try:value,_,_=reader.generate(DIRECT,'Question: '+r['question'],r['candidate_pages'],64)
        finally:reader.model.generate=original
        output=captured['out'];helper.CHECK=CHECK.format(candidate=value['answer']);tail,_=helper.suffix(reader,output);full=torch.cat([output.sequences,tail],1).clone();old=captured['kwargs'];mask=torch.cat([old['attention_mask'],torch.ones((1,full.shape[1]-old['attention_mask'].shape[1]),device='cuda',dtype=old['attention_mask'].dtype)],1);counts=[0];cache=regular_cache(output.past_key_values,counts=counts);length=int(cache.get_seq_length());next_length=int(full.shape[1]-length);core=reader.model
        if a.functional_recurrent_cache:
            from systems.b146_cached_confidence_probe.cache_grad import functional_recurrent_cache
            info['functional_recurrent_cache_layers']=functional_recurrent_cache(cache)
        targets=[n for n,m in core.named_modules() if 'language_model.layers.' in n and isinstance(m,torch.nn.Linear)];assert targets,'No decoder linear modules found'
        wrapped=get_peft_model(core,LoraConfig(r=4,lora_alpha=8,lora_dropout=0.,bias='none',target_modules=targets,task_type='CAUSAL_LM'));wrapped.eval();params=[p for p in wrapped.parameters() if p.requires_grad];assert params
        kwargs={'attention_mask':mask,'past_key_values':cache,'use_cache':True,'logits_to_keep':1}
        for k in ['token_type_ids','mm_token_type_ids']:
            if k in old:
                v=old[k];kwargs[k]=torch.cat([v,torch.zeros((1,full.shape[1]-v.shape[1]),dtype=v.dtype,device=v.device)],1)
        kwargs['position_ids']=core._prepare_position_ids_for_generation(full,kwargs)
        prepared=core.prepare_inputs_for_generation(full,next_sequence_length=next_length,is_first_iteration=False,**kwargs);assert prepared['input_ids'].shape[1]==next_length
        positions=[];hook=reader.norm.register_forward_hook(lambda m,i,o:positions.append(int((o[0] if isinstance(o,tuple) else o).shape[1])))
        try:
            with torch.enable_grad():
                logits=core(**prepared).logits[0,-1].float();aid=helper.choice_ids(reader.processor.tokenizer,'A');bid=helper.choice_ids(reader.processor.tokenizer,'B');ab=torch.stack([torch.logsumexp(logits[aid],0),torch.logsumexp(logits[bid],0)]);target=1-int(ab.argmax());loss=torch.nn.functional.cross_entropy(ab[None],torch.tensor([target],device='cuda'));loss.backward()
        finally:hook.remove()
        gradients=[p.grad for p in params if p.grad is not None];assert gradients and all(torch.isfinite(g).all() for g in gradients);norm=float(torch.stack([g.float().square().sum() for g in gradients]).sum().sqrt());assert norm>0
        assert positions==[next_length],positions
        optimizer=torch.optim.SGD(params,lr=1e-4);optimizer.step();optimizer.zero_grad(set_to_none=True)
        with wrapped.disable_adapter():after,_,_=reader.generate(DIRECT,'Question: '+r['question'],r['candidate_pages'],64)
        assert after['answer']==value['answer'],'Disabled-adapter answer changed'
        info.update(success=True,decoder_linear_targets=len(targets),trainable_parameters=sum(p.numel() for p in params),cache_tensors_regularized=counts[0],cached_prefix_tokens=length,suffix_positions_processed=next_length,gradient_norm=norm,functional_loss=float(loss.detach()),disabled_adapter_answer_unchanged=True,wall_seconds=time.perf_counter()-start)
    except Exception as e:
        info.update(success=False,error=repr(e),wall_seconds=time.perf_counter()-start);atomic(dest,info);raise
    atomic(dest,info);print(json.dumps(info),flush=True)
if __name__=='__main__':main()
