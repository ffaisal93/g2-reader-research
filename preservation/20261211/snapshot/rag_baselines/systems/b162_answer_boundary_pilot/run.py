"""Matched FIT pilot: original, answer-first, and actual answer-boundary stop."""
import argparse,hashlib,json,re,time,random
from systems.b160_answer_first_pilot.run import reserve,answer_first,ROOT,SOURCE
from systems.b139_shared_prefix_controller.run import context,reader_prompt,GENERIC_QA_PROMPT,extract_sections
from systems.b156_native_source_clean_policy.native import atomic
HERE=ROOT/'experiments/b162_answer_boundary_pilot'
HEADING=re.compile(r'(?im)^[ \t]*#{1,6}[ \t]*Evidence\b')

def boundary_call(reader,prompt,features=False,return_features=False,pages=None):
    import torch
    from transformers import StoppingCriteria,StoppingCriteriaList
    original=reader.model.generate
    def generate(*args,**kwargs):
        prompt_length=kwargs['input_ids'].shape[1]
        class AnswerDone(StoppingCriteria):
            def __call__(self,input_ids,scores,**extra):
                # Bounded suffix decoding; its synchronization/CPU time is
                # included in the measured generation interval and latency.
                begin=max(prompt_length,input_ids.shape[1]-64)
                text=reader.processor.tokenizer.decode(input_ids[0,begin:],skip_special_tokens=True)
                return torch.full((input_ids.shape[0],),bool(HEADING.search(text)),dtype=torch.bool,device=input_ids.device)
        kwargs['stopping_criteria']=StoppingCriteriaList(list(kwargs.get('stopping_criteria',[]))+[AnswerDone()])
        return original(*args,**kwargs)
    reader.model.generate=generate
    try:
        result=reader.generate('',prompt,pages=pages,cap=512,features=features)
        return result if return_features else result[0]
    finally:reader.model.generate=original

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);a=p.parse_args()
    from systems.b138_state_aware_cascade.runner import Reader
    rows=reserve()[a.shard_index::8];reader=None
    for r in rows:
        stem=hashlib.sha256(r['id'].encode()).hexdigest();dest=HERE/'records'/a.family/(stem+'.json')
        if dest.exists():continue
        if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
        prompt=reader_prompt(r['question'],GENERIC_QA_PROMPT,'text',context(r['original_chunks']));revised=answer_first(prompt)
        modes=['baseline','answer_first','answer_boundary'];random.Random('boundary-balanced-v2'+r['id']).shuffle(modes)
        arms={};warmup={}
        for phase in ['excluded_shape_warmup','measured']:
            for mode in modes:
                tick=time.perf_counter()
                value=boundary_call(reader,revised) if mode=='answer_boundary' else reader.generate('',prompt if mode=='baseline' else revised,cap=512)[0]
                value=dict(generation=value,answer=extract_sections(value['answer'])['Answer'],response_seconds=time.perf_counter()-tick)
                (warmup if phase=='excluded_shape_warmup' else arms)[mode]=value
        old=json.loads((ROOT/'experiments/b160_answer_first_pilot/records'/a.family/(stem+'.json')).read_text())
        atomic(dest,dict(id=r['id'],family=a.family,question=r['question'],stratum=r['stratum'],source_group_id=r['source_group_id'],
            arms=arms,order=modes,fit_only=True,reference_used_by_generation=False,
            cached_answer_parity={mode:arms[mode]['answer']==old[mode]['answer'] for mode in ['baseline','answer_first']},
            hard_output_cap=512,all_three_modes_measured_on_same_replica=True,stop_overhead_included=True,
            timing_protocol='All methods warmed on the same question, then measured in an independent hash-shuffled order; steady-state intervals, not cold-start or allocated billing.',
            excluded_warmup_gpu_seconds={m:warmup[m]['generation']['generation_gpu_seconds'] for m in modes},
            warmup_answer_parity={m:warmup[m]['answer']==arms[m]['answer'] for m in modes},
            answer_boundary_preserves_full_answer=arms['answer_boundary']['answer']==arms['answer_first']['answer']))
        print(json.dumps(dict(family=a.family,id=r['id'],matched_modes_complete=True)),flush=True)

if __name__=='__main__':main()
