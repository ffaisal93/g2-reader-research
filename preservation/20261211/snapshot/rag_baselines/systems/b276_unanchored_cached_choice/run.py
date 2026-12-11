"""FIT-only observed-answer choice; compare source-only vs draft-history cache.

No learning, no question reference in any inference prompt. A prompt-only cache
snapshot is captured before the assistant generates its draft. This matters for
hybrid recurrent models: cropping the later attention cache cannot rewind state.
"""
import argparse, copy, functools, hashlib, json, os, time
from pathlib import Path
import torch
from systems.b156_native_source_clean_policy.native import ROOT, read, atomic
from systems.b173_cached_policy_grad_smoke.run import GENERATION_ONLY
from systems.b175_cached_value_prompt.core import ab_ids

HERE=ROOT/'experiments/b276_unanchored_cached_choice'
DATA=ROOT/'experiments/b274_source_view_operator_probe'
FAMILIES=['q3','q35','gemma4_e4b']
QUERY='Use the retrieved document sources already provided to choose the answer that is factually supported and answers every requested part. Neither candidate is trusted. Check matching entities, values, units and conditions; do not choose merely by length or style. If both are equally supported and complete, choose A. Return only A or B.\nQuestion: {question}\nCandidate A:\n{a}\nCandidate B:\n{b}'

def capture(reader,system,user,pages):
    generate=reader.model.generate;forward=reader.model.forward;state={};prefix={}
    @functools.wraps(forward)
    def wrapped_forward(*args,**kwargs):
        out=forward(*args,**kwargs)
        if not prefix:
            # Snapshot the actual prefill, including DeltaNet's recurrent state.
            assert out.past_key_values is not None
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
            prefix['cache']=copy.deepcopy(out.past_key_values)
            end.record();torch.cuda.synchronize();prefix['copy_gpu_seconds']=start.elapsed_time(end)/1000
        return out
    @functools.wraps(generate)
    def wrapped_generate(*args,**kwargs):
        out=generate(*args,**kwargs)
        state.update(sequence=out.sequences.detach(),cache=out.past_key_values,inputs={k:v for k,v in kwargs.items() if k not in GENERATION_ONLY})
        return out
    reader.model.forward=wrapped_forward;reader.model.generate=wrapped_generate
    try:value=reader.generate(system,user,pages,cap=512)[0]
    finally:reader.model.forward=forward;reader.model.generate=generate
    prompt_ids=state['inputs']['input_ids'];length=int(prefix['cache'].get_seq_length())
    assert length==prompt_ids.shape[-1],(length,prompt_ids.shape)
    eos=reader.model.generation_config.eos_token_id;eos=eos[0] if isinstance(eos,list) else eos
    prefix.update(sequence=torch.cat([prompt_ids,torch.tensor([[eos]],device=prompt_ids.device)],-1),inputs=state['inputs'])
    return value,state,prefix

def score(reader,state,question,a,b):
    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);tick=time.perf_counter();start.record()
    sequence=state['sequence'];length=int(state['cache'].get_seq_length());assert length==sequence.shape[-1]-1
    eos=reader.model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
    if int(sequence[0,-1]) in eos:sequence=sequence[:,:-1]
    sentinel='OBSERVEDCHOICEBOUNDARY276'
    messages=[dict(role='user',content='Question'),dict(role='assistant',content=sentinel),dict(role='user',content=QUERY.format(question=question,a=a,b=b))]
    rendered=reader.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    suffix=reader.processor.tokenizer.encode(rendered.split(sentinel,1)[1],add_special_tokens=False)
    full=torch.cat([sequence,torch.tensor([suffix],device=sequence.device)],-1)
    kwargs={k:v for k,v in state['inputs'].items() if k not in ['input_ids','attention_mask','position_ids','past_key_values']}
    for k in ['token_type_ids','mm_token_type_ids']:
        if kwargs.get(k) is not None:
            v=kwargs[k];kwargs[k]=torch.cat([v,torch.zeros((*v.shape[:-1],full.shape[-1]-v.shape[-1]),device=v.device,dtype=v.dtype)],-1)
    kwargs.update(attention_mask=torch.ones_like(full),past_key_values=copy.deepcopy(state['cache']),use_cache=True)
    positions=reader.model._prepare_position_ids_for_generation(full,dict(kwargs,input_ids=full))
    x=reader.model.prepare_inputs_for_generation(full,next_sequence_length=full.shape[-1]-length,position_ids=positions,is_first_iteration=False,**kwargs)
    assert not any(x.get(k) is not None for k in ['pixel_values','pixel_values_videos']),'Image encoding repeated'
    x['logits_to_keep']=1
    with torch.inference_mode():out=reader.model(**x,return_dict=True)
    ids=ab_ids(reader);logits=out.logits[0,-1].float();ab=logits[ids];prob=float(torch.softmax(ab,-1)[1]);top=int(logits.argmax());end.record();torch.cuda.synchronize()
    return dict(probability_B=prob,ab_logits=ab.cpu().tolist(),top_token=reader.processor.tokenizer.decode([top]),top_token_is_AB=top in ids,query_gpu_seconds=start.elapsed_time(end)/1000,query_wall_seconds=time.perf_counter()-tick,new_query_tokens=int(x['input_ids'].shape[-1]),no_image_reencoding=True,cache_copy_in_timing=True)

def main():
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b183_joint_cheap_control.run import BASE
    from systems.b139_shared_prefix_controller.run import context
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=8);p.add_argument('--limit',type=int,default=8);args=p.parse_args();reader=Reader(args.family,args.model)
    rows=read(DATA/'INPUTS.jsonl')[:args.limit]
    for r in rows[args.shard_index::args.num_shards]:
        dest=HERE/'records'/args.family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')
        if dest.exists():continue
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-100:return
        old=json.loads((DATA/'records'/args.family/'joint_neutral'/dest.name).read_text())['generation'];text=json.loads((DATA/'records'/args.family/'text_neutral'/dest.name).read_text())['generation']['answer']
        value,history,prefix=capture(reader,BASE,'Question: '+r['question']+'\n\nRetrieved supporting text chunks:\n'+context(r['policy_chunks']),r['candidate_pages'])
        assert value['answer']==old['answer'],('Snapshot altered unchanged root',r['id'],args.family)
        decisions={}
        for name,state in [('source_only',prefix),('draft_history',history)]:
            decisions[name]={}
            for order,a,b in [('joint_first',value['answer'],text),('text_first',text,value['answer'])]:
                decisions[name][order]=score(reader,state,r['question'],a,b)
        atomic(dest,dict(id=r['id'],family=args.family,root_generation=value,root_answer_byte_exact=True,prompt_cache_length=int(prefix['cache'].get_seq_length()),full_cache_length=int(history['cache'].get_seq_length()),prefix_copy_gpu_seconds=prefix['copy_gpu_seconds'],decisions=decisions,candidates=dict(joint=value['answer'],text=text),fit_only=True,weight_updates=0,technical_snapshot_and_selection_diagnostic=True,no_serving_or_unbiased_quality_claim=True))
        print(json.dumps(dict(family=args.family,id=r['id'],complete=True)),flush=True);del history,prefix

if __name__=='__main__':main()
