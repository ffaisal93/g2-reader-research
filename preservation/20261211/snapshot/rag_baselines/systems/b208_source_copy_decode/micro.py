"""Small cache/block-forward probe before implementing speculative decoding.

Known reference continuations are used ONLY to probe kernels and numerical
parity. This is not an online proposer or an end-to-end speed measurement.
"""
import argparse,copy,functools,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from systems.b191_joint_first_value.collect import ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b139_shared_prefix_controller.run import BASE_SYSTEM,answer
from systems.b173_cached_policy_grad_smoke.run import GENERATION_ONLY
HERE=ROOT/'experiments/b208_source_copy_decode'

def prepared(reader,state,cache,tokens,next_sequence_length=None):
    original=state['inputs'];full=torch.cat([original['input_ids'],tokens],-1)
    kwargs={k:v for k,v in original.items() if k not in ['input_ids','attention_mask','position_ids','past_key_values']}
    for key in ['token_type_ids','mm_token_type_ids']:
        if kwargs.get(key) is not None:
            v=kwargs[key];kwargs[key]=torch.cat([v,torch.zeros((*v.shape[:-1],full.shape[-1]-v.shape[-1]),device=v.device,dtype=v.dtype)],-1)
    kwargs.update(attention_mask=torch.ones_like(full),past_key_values=cache,use_cache=True)
    owner=reader.model.model
    if state['rope'] is not None:owner.rope_deltas=state['rope'].clone()
    if state.get('initial_positions') is not None:
        initial=state['initial_positions']; length=full.shape[-1]-initial.shape[-1]; steps=torch.arange(1,length+1,device=initial.device,dtype=initial.dtype); positions=torch.cat([initial,initial[...,-1:]+steps],-1)
    else:positions=reader.model._prepare_position_ids_for_generation(full,dict(kwargs,input_ids=full))
    value=reader.model.prepare_inputs_for_generation(full,next_sequence_length=(tokens.shape[-1] if next_sequence_length is None else next_sequence_length),position_ids=positions,is_first_iteration=False,**kwargs)
    value['logits_to_keep']=0
    assert not any(value.get(k) is not None for k in ['pixel_values','pixel_values_videos'])
    return value

def main():
    from systems.b138_state_aware_cascade.runner import Reader
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);a=p.parse_args();reader=None
    bank=ROOT/'experiments/b194_joint_reuse_value';source={r['id']:r for r in read(SOURCE/'splits/calibration/generation.jsonl')}
    candidates=[json.loads(p.read_text()) for p in (bank/'states/calibration'/a.family).glob('*.json')];candidates=[r for r in candidates if r['continuation_trace'][-1]['output_tokens']>=24]
    candidates=sorted(candidates,key=lambda r:hashlib.sha256(('copy-micro208'+r['id']).encode()).hexdigest())[:4]
    for r in candidates[a.shard_index::4]:
        dest=HERE/'micro'/a.family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')
        if dest.exists():continue
        if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
        user='Original question:\n'+source[r['id']]['question']+'\n\nDirect answer draft from images and supporting text:\n'+r['joint_answer']+'\n\nGrounded visual evidence note:\n'+r['continuation_trace'][2]['answer']
        original=reader.model.generate;captured={}
        @functools.wraps(original)
        def capture(*args,**kwargs):
            out=original(*args,**kwargs);captured.update(sequence=out.sequences.detach().clone(),cache=out.past_key_values,inputs={k:v for k,v in kwargs.items() if k not in GENERATION_ONLY});return out
        reader.model.generate=capture
        try:
            reference=reader.generate(BASE_SYSTEM,user,cap=512)[0];prompt_len=reference['input_tokens'];continuation=captured['sequence'][:,prompt_len:].clone();captured.clear()
            first=reader.generate(BASE_SYSTEM,user,cap=1)[0]
        finally:reader.model.generate=original
        state=dict(captured,rope=getattr(reader.model.model,'rope_deltas',None));assert state['cache'].get_seq_length()==prompt_len
        assert torch.equal(state['sequence'][:,-1],continuation[:,0])
        measures={}
        for k in [1,4,8,16]:
            rows=[];parity=[]
            for trial in range(4):
                cache=copy.deepcopy(state['cache']);inputs=prepared(reader,state,cache,continuation[:,:k]);torch.cuda.synchronize();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);tick=time.perf_counter();start.record()
                with torch.inference_mode():v=reader.model(**inputs,return_dict=True).logits[0].float();pred=v.argmax(-1)
                end.record();torch.cuda.synchronize();gpu=start.elapsed_time(end)/1000;wall=time.perf_counter()-tick
                assert pred.shape[0]==k
                parity.append(bool(torch.equal(pred,continuation[0,1:k+1])))
                if trial:rows.append(dict(gpu_seconds=gpu,response_seconds=wall))
                del inputs,v,pred,cache
            measures[str(k)]=dict(mean_gpu_seconds=float(np.mean([x['gpu_seconds'] for x in rows])),mean_response_seconds=float(np.mean([x['response_seconds'] for x in rows])),block_argmax_matches_sequential_reference=all(parity))
        # A rejected block must leave no hidden recurrent-state contamination.
        before=copy.deepcopy(state['cache']);bad=continuation[:,:8].clone();bad[0,3]=(bad[0,3]+123)%reader.model.config.get_text_config().vocab_size
        with torch.inference_mode():reader.model(**prepared(reader,state,copy.deepcopy(before),bad),return_dict=True)
        with torch.inference_mode():restored=reader.model(**prepared(reader,state,copy.deepcopy(before),continuation[:,:2]),return_dict=True).logits[0,-1].argmax()
        rollback=bool(restored==continuation[0,2]);checks=dict(raw_reference_parity=reference['answer']==r['continuation_trace'][-1]['answer'],first_token_parity=True,rollback_replay_argmax_parity=rollback)
        atomic(dest,dict(id=r['id'],family=a.family,checks=checks,block_costs=measures,prompt_tokens=prompt_len,reference_output_tokens=reference['output_tokens'],known_future_tokens_used_only_for_microbenchmark=True,
            snapshots_outside_forward_timing=True,end_to_end_speculative_decoder_not_implemented=True,confirmation_used=False))
        print(json.dumps(dict(family=a.family,id=r['id'],checks=checks,block_costs=measures)),flush=True)

if __name__=='__main__':main()
