"""Mechanism diagnostic: compare self-answer cache with question-only cache.

Reuse a snapshot taken immediately after the original image/question prefill.
The alternative check sees an empty prior assistant turn, then the exact quoted
candidate. No second vision forward and no recurrent-state rollback assumed.
"""
import argparse,hashlib,json,time,types
from pathlib import Path
import numpy as np
import torch
from systems.b138_state_aware_cascade.runner import ROOT,DIRECT,atomic
from systems.b146_cached_confidence_probe.reader import ProbeReader,CHECK
from systems.b146_cached_confidence_probe.gradient_smoke import regular_cache
from systems.b146_cached_confidence_probe import smoke as helper
HERE=ROOT/'experiments/b150_prefill_confidence_probe'

def tensor_bytes(obj,seen=None):
    if seen is None:seen=set()
    if id(obj) in seen:return 0
    seen.add(id(obj))
    if isinstance(obj,torch.Tensor):return obj.numel()*obj.element_size()
    if callable(obj) or isinstance(obj,(str,int,float,bool,type(None),torch.dtype,torch.device,type)):return 0
    if isinstance(obj,dict):return sum(tensor_bytes(v,seen) for v in obj.values())
    if isinstance(obj,(list,tuple)):return sum(tensor_bytes(v,seen) for v in obj)
    return sum(tensor_bytes(v,seen) for v in vars(obj).values()) if hasattr(obj,'__dict__') else 0

def compare(reader,row):
    captures={};snapshot={};original=reader.model.generate
    def first_prefill(module,args,output):
        if snapshot:return
        assert output.past_key_values is not None
        e0=torch.cuda.Event(enable_timing=True);e1=torch.cuda.Event(enable_timing=True);e0.record();tick=time.perf_counter()
        with torch.inference_mode(False),torch.no_grad():cache=regular_cache(output.past_key_values)
        e1.record();snapshot.update(cache=cache,e0=e0,e1=e1,wall_seconds=time.perf_counter()-tick,bytes=tensor_bytes(cache))
    def capture(*args,**kwargs):
        output=original(*args,**kwargs)
        if not captures:captures.update(output=output,kwargs=kwargs)
        return output
    hook=reader.model.register_forward_hook(first_prefill);reader.model.generate=capture
    try:anchored,h,f=reader.candidate(DIRECT,'Question: '+row['question'],row['candidate_pages'],256)
    finally:hook.remove();reader.model.generate=original
    assert anchored['candidate_answer'],'No candidate for the paired mechanism check'
    old=captures['kwargs'];prefix=old['input_ids'];cache=snapshot['cache'];assert cache.get_seq_length()==prefix.shape[1],('Snapshot is not question-only',cache.get_seq_length(),prefix.shape)
    helper.CHECK=CHECK.format(candidate=anchored['candidate_answer']);tail,_=helper.suffix(reader,types.SimpleNamespace(sequences=prefix));full=torch.cat([prefix,tail],1);mask=torch.cat([old['attention_mask'],torch.ones((1,tail.shape[1]),dtype=old['attention_mask'].dtype,device='cuda')],1)
    excluded={'input_ids','attention_mask','max_new_tokens','return_dict_in_generate','output_logits','use_cache','do_sample','num_beams','pixel_values','pixel_values_videos','image_grid_thw','video_grid_thw','pixel_attention_mask','pixel_position_ids'}
    kwargs={k:v for k,v in old.items() if k not in excluded}
    for name in ['token_type_ids','mm_token_type_ids']:
        if name in old:
            value=old[name];kwargs[name]=torch.cat([value,torch.zeros((1,tail.shape[1]),dtype=value.dtype,device=value.device)],1)
    kwargs.update(input_ids=full,attention_mask=mask,past_key_values=cache,max_new_tokens=1,return_dict_in_generate=True,output_logits=True,use_cache=True,do_sample=False,num_beams=1)
    positions=[]
    handle=reader.norm.register_forward_hook(lambda m,i,o:positions.append(int((o[0] if isinstance(o,tuple) else o).shape[1])))
    e0=torch.cuda.Event(enable_timing=True);e1=torch.cuda.Event(enable_timing=True);tick=time.perf_counter();e0.record()
    try:
        with torch.inference_mode():out=original(**kwargs)
    finally:handle.remove()
    e1.record();torch.cuda.synchronize();assert positions==[tail.shape[1]],('Unexpected uncached positions',positions,tail.shape)
    logits=out.logits[0][0].float();aid=helper.choice_ids(reader.processor.tokenizer,'A');bid=helper.choice_ids(reader.processor.tokenizer,'B');ab=torch.stack([torch.logsumexp(logits[aid],0),torch.logsumexp(logits[bid],0)]);pa=float(torch.softmax(ab,0)[0]);mass=float(torch.softmax(logits,0)[aid+bid].sum());unanchored={'probability_A_given_AB':pa,'AB_mass':mass,'full_probability_A':pa*mass,'check_gpu_seconds':e0.elapsed_time(e1)/1000,'check_wall_seconds':time.perf_counter()-tick,'cached_question_tokens':int(prefix.shape[1]),'new_suffix_tokens':int(tail.shape[1]),'processed_positions':positions,'vision_encoder_rerun':False,'previous_model_answer_in_cache':False}
    return {'candidate':anchored['candidate_answer'],'anchored':anchored,'unanchored':unanchored,'snapshot_bytes':snapshot['bytes'],'snapshot_gpu_seconds':snapshot['e0'].elapsed_time(snapshot['e1'])/1000,'snapshot_enqueue_wall_seconds':snapshot['wall_seconds'],'base_answer_generation_weights_unchanged':True,'weights_trained':False,'diagnostic_only_not_accuracy_or_efficiency_success':True}

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--index',type=int,required=True);a=p.parse_args();rows=list(map(json.loads,(ROOT/'experiments/b143_clean_adaptive_controller/CLEAN_GENERATION.jsonl').read_text().splitlines()))
    if a.index<3:
        row=next(r for r in rows if r['id']=='original_5562074e29027222d2fb48fd');selection='Known high-confidence calibration counting error; outcome-selected mechanism diagnostic, no aggregate performance claim'
    else:
        row=sorted([r for r in rows if r['cascade_split']=='fit'],key=lambda r:hashlib.sha256(('prefill-cache-functional-v1'+r['id']).encode()).hexdigest())[a.index];selection='Hash-selected FIT example for cache mechanics'
    reader=ProbeReader(a.family,a.model);result=compare(reader,row);result.update(family=a.family,id=row['id'],selection=selection,question=row['question']);atomic(HERE/'smoke'/a.family/(str(a.index)+'.json'),result)
    print(json.dumps({'family':a.family,'index':a.index,'success':True,'anchored_P_A':result['anchored']['probe_probability_A_given_AB']*result['anchored']['probe_AB_probability_mass'],'unanchored_P_A':result['unanchored']['full_probability_A'],'snapshot_bytes':result['snapshot_bytes']}),flush=True)
if __name__=='__main__':main()
