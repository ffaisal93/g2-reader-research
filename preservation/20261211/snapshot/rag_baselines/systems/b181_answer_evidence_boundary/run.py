"""Retain answer AND evidence; halt only before the third reasoning section."""
import argparse,functools,hashlib,json,random,re,time
from systems.b160_answer_first_pilot.run import ROOT,SOURCE,reserve,answer_first
from systems.b139_shared_prefix_controller.run import reader_prompt,GENERIC_QA_PROMPT,context,extract_sections,combine_prompt,final_answer
from systems.b156_native_source_clean_policy.native import atomic
HERE=ROOT/'experiments/b181_answer_evidence_boundary'


def boundary(reader,prompt):
    import torch
    from transformers import StoppingCriteria,StoppingCriteriaList
    original=reader.model.generate
    @functools.wraps(original)
    def generate(*args,**kwargs):
        first=kwargs['input_ids'].shape[-1]
        class Done(StoppingCriteria):
            def __call__(self,input_ids,scores,**extra):
                suffix=reader.processor.tokenizer.decode(input_ids[0,max(first,input_ids.shape[-1]-64):],skip_special_tokens=True)
                return torch.tensor([bool(re.search(r'(?im)^[ \t]*#{1,6}[ \t]*Chain[ \t]+of[ \t]+Thought\b',suffix))],device=input_ids.device)
        kwargs['stopping_criteria']=StoppingCriteriaList([Done()]);return original(*args,**kwargs)
    reader.model.generate=generate
    try:return reader.generate('',prompt,cap=512)[0]
    finally:reader.model.generate=original


def main():
    from systems.b138_state_aware_cascade.runner import Reader
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=16);a=p.parse_args()
    rows=reserve()[a.shard_index::a.num_shards];reader=None
    for row in rows:
        stem=hashlib.sha256(row['id'].encode()).hexdigest();dest=HERE/'records'/a.family/(stem+'.json')
        if dest.exists():continue
        if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
        prompt=answer_first(reader_prompt(row['question'],GENERIC_QA_PROMPT,'text',context(row['original_chunks'])))
        order=['full_answer_first','answer_and_evidence'];random.Random('keep-evidence181'+row['id']).shuffle(order)
        warm={};values={}
        for phase in ['warm','measured']:
            for mode in order:
                value=reader.generate('',prompt,cap=512)[0] if mode=='full_answer_first' else boundary(reader,prompt)
                (warm if phase=='warm' else values)[mode]=value
        assert all(warm[k]['answer']==v['answer'] for k,v in values.items())
        old=json.loads((ROOT/'experiments/b160_answer_first_pilot/records'/a.family/(stem+'.json')).read_text())
        assert values['full_answer_first']['answer']==old['answer_first']['generation']['answer'],'Reordered text control drifted'
        visual=json.loads((SOURCE/'prefix/fit'/a.family/(stem+'.json')).read_text())['raw_prefix']
        user=combine_prompt(row['question'],extract_sections(visual),extract_sections(values['answer_and_evidence']['answer']))
        solver_warm=reader.generate('',user,cap=1000)[0];solver=reader.generate('',user,cap=1000)[0]
        assert solver_warm['answer']==solver['answer']
        atomic(dest,dict(id=row['id'],family=a.family,source_group_id=row['source_group_id'],text=values,
            answer=final_answer(solver['answer']),solver=solver,order=order,fit_only=True,confirmation_used=False,
            no_visual_or_solver_prompt_change=True,all_warmup_parity=True,
            text_answer_identity=extract_sections(values['full_answer_first']['answer'])['Answer']==extract_sections(values['answer_and_evidence']['answer'])['Answer'],
            scope='Paired text-reader intervals and final-fusion answer only; upstream visual stages cached, not whole-program timing.'))
        print(json.dumps(dict(family=a.family,id=row['id'],complete=True)),flush=True)


if __name__=='__main__':main()
