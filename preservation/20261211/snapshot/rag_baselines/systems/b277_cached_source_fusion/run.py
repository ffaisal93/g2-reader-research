"""Small FIT control: fuse the same two drafts with/without original sources.

The retained source-prefill cache is captured by B276 before any draft. Neither
reference answers nor teacher signals enter online generation. No tuning here.
"""
import argparse, copy, hashlib, json, os, time
import torch
from systems.b276_unanchored_cached_choice.run import capture, DATA, FAMILIES
from systems.b156_native_source_clean_policy.native import ROOT, read, atomic
HERE=ROOT/'experiments/b277_cached_source_fusion'
PROMPT='Answer the question completely and factually. The two candidate answers below may contain errors or omit requested information. Use the original retrieved document sources when available to resolve disagreements and retain every supported requested item. Neither candidate has automatic priority; do not change a fact merely because another draft differs. Avoid unsupported extra details. Return only the concise complete final answer, without discussing the candidates.\nQuestion: {question}\nCandidate A:\n{a}\nCandidate B:\n{b}'

def selected_rows():
    rows=read(DATA/'INPUTS.jsonl')
    return [r for stratum in sorted({r['stratum'] for r in rows}) for r in [x for x in rows if x['stratum']==stratum][:4]]

def prepared(reader,state,query):
    sequence=state['sequence'];length=int(state['cache'].get_seq_length());assert length==sequence.shape[-1]-1
    eos=reader.model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
    if int(sequence[0,-1]) in eos:sequence=sequence[:,:-1]
    sentinel='SOURCEFUSIONBOUNDARY277';messages=[dict(role='user',content='Question'),dict(role='assistant',content=sentinel),dict(role='user',content=query)]
    rendered=reader.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False);suffix=reader.processor.tokenizer.encode(rendered.split(sentinel,1)[1],add_special_tokens=False);full=torch.cat([sequence,torch.tensor([suffix],device=sequence.device)],-1)
    kwargs={k:v for k,v in state['inputs'].items() if k not in ['input_ids','attention_mask','position_ids','past_key_values']}
    for k in ['token_type_ids','mm_token_type_ids']:
        if kwargs.get(k) is not None:
            v=kwargs[k];kwargs[k]=torch.cat([v,torch.zeros((*v.shape[:-1],full.shape[-1]-v.shape[-1]),device=v.device,dtype=v.dtype)],-1)
    kwargs.update(attention_mask=torch.ones_like(full),past_key_values=copy.deepcopy(state['cache']),use_cache=True);positions=reader.model._prepare_position_ids_for_generation(full,dict(kwargs,input_ids=full));x=reader.model.prepare_inputs_for_generation(full,next_sequence_length=full.shape[-1]-length,position_ids=positions,is_first_iteration=False,**kwargs);assert x.get('pixel_values') is None;x['logits_to_keep']=1
    return x,full

def generate(reader,state,query,cap=512):
    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);tick=time.perf_counter();start.record();x,sequence=prepared(reader,state,query);tokens=[];eos=reader.model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
    with torch.inference_mode():
        out=reader.model(**x,return_dict=True);position=x['position_ids'][...,-1:].clone();del x
        for step in range(cap):
            token=int(out.logits[0,-1].argmax());tokens.append(token)
            if token in eos or len(tokens)==cap:break
            sequence=torch.cat([sequence,torch.tensor([[token]],device=sequence.device)],-1);position=position+1;kwargs=dict(past_key_values=out.past_key_values,use_cache=True,attention_mask=torch.ones_like(sequence));x=reader.model.prepare_inputs_for_generation(sequence,next_sequence_length=1,position_ids=position,is_first_iteration=False,**kwargs);assert x.get('pixel_values') is None;x['logits_to_keep']=1;del out;out=reader.model(**x,return_dict=True)
    end.record();torch.cuda.synchronize()
    return dict(answer=reader.processor.tokenizer.decode(tokens,skip_special_tokens=True).strip(),output_tokens=len(tokens),max_tokens=cap,generation_gpu_seconds=start.elapsed_time(end)/1000,wall_seconds=time.perf_counter()-tick,no_image_reencoding=True,query_cache_copy_and_preparation_included=True,thinking=False)

def main():
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b183_joint_cheap_control.run import BASE
    from systems.b139_shared_prefix_controller.run import context
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=8);args=p.parse_args();reader=Reader(args.family,args.model)
    for r in selected_rows()[args.shard_index::args.num_shards]:
        name=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';dest=HERE/'records'/args.family/name
        if dest.exists():continue
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-150:return
        old=json.loads((DATA/'records'/args.family/'joint_neutral'/name).read_text())['generation']['answer'];text=json.loads((DATA/'records'/args.family/'text_neutral'/name).read_text())['generation']['answer']
        value,history,prefix=capture(reader,BASE,'Question: '+r['question']+'\n\nRetrieved supporting text chunks:\n'+context(r['policy_chunks']),r['candidate_pages']);assert value['answer']==old;del history
        query=PROMPT.format(question=r['question'],a=old,b=text)
        # Source context first; the fresh text-only call may reset model rope state.
        sourced=generate(reader,prefix,query);del prefix
        answer_only=reader.generate(BASE,query,cap=512)[0]
        atomic(dest,dict(id=r['id'],family=args.family,root_generation=value,root_byte_exact=True,source_cached=sourced,answer_only=answer_only,fit_only=True,no_weight_updates=True,no_inference_reference=True,not_a_warm_serving_comparison=True))
        print(json.dumps(dict(id=r['id'],family=args.family,complete=True)),flush=True)

if __name__=='__main__':main()
