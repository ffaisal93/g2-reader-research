"""LOCATE descriptions are not passed to GROUND; test IDs-only contract."""
import argparse,functools,hashlib,json,random,time
from systems.b160_answer_first_pilot.run import ROOT,SOURCE,reserve
from systems.b139_shared_prefix_controller.run import PROMPTS,SOLVER,parse_page_ids,answer
from systems.b156_native_source_clean_policy.native import atomic
from systems.b177_role_boundary_pipeline.run import evidence_only
HERE=ROOT/'experiments/b185_user_compact_location'
LOCATE='<LOCATE> Identify every supplied image needed to answer all requested parts. Return only one JSON array of the relevant visible image IDs. Do not include region descriptions, explanations, or the answer.'


def locate(reader,system,user,pages,compact):
    if not compact:return reader.generate(system,user,pages,cap=192)[0]
    import torch
    from transformers import StoppingCriteria,StoppingCriteriaList
    original=reader.model.generate;allowed={p['id'] for p in pages}
    @functools.wraps(original)
    def generate(*args,**kwargs):
        first=kwargs['input_ids'].shape[-1]
        class Done(StoppingCriteria):
            def __call__(self,input_ids,scores,**extra):
                text=reader.processor.tokenizer.decode(input_ids[0,first:],skip_special_tokens=True);begin=text.find('[');valid=False
                if begin>=0:
                    try:
                        value,end=json.JSONDecoder().raw_decode(text[begin:]);valid=isinstance(value,list) and bool(value) and all(isinstance(v,str) and v in allowed for v in value)
                    except (json.JSONDecodeError,ValueError):pass
                return torch.tensor([valid],device=input_ids.device)
        kwargs['stopping_criteria']=StoppingCriteriaList([Done()]);return original(*args,**kwargs)
    reader.model.generate=generate
    try:return reader.generate(system,user,pages,cap=192)[0]
    finally:reader.model.generate=original


def main():
    from systems.b138_state_aware_cascade.runner import Reader
    p=argparse.ArgumentParser();p.add_argument('--family',default='q35');p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);a=p.parse_args()
    reader=None
    for row in reserve()[a.shard_index::8]:
        stem=hashlib.sha256(row['id'].encode()).hexdigest();dest=HERE/'records/q35'/(stem+'.json')
        if dest.exists():continue
        if reader is None:reader=Reader('q35',a.model);reader.generate('','Reply OK.',cap=1)
        old=json.loads((ROOT/'experiments/b159_native_refinement_value/reference/q35'/(stem+'.json')).read_text());stages=old['stages']
        pages=row['candidate_pages'];allowed=[v['id'] for v in pages]
        user='Original question: '+row['question']+'\nEvidence request: '+stages['search']['answer']
        modes=['original','compact'];random.Random('compact-locate182'+row['id']).shuffle(modes);warm={};values={}
        for phase in ['warm','measured']:
            for mode in modes:
                v=locate(reader,PROMPTS['locate'] if mode=='original' else LOCATE,user+('\n\nSelect pages for this evidence request; do not answer the original question. Return only a JSON array of image IDs from this allowed list: '+json.dumps(allowed)+'. Include every needed page and no explanations.' if mode=='compact' else ''),pages,mode=='compact')
                (warm if phase=='warm' else values)[mode]=v
        assert all(warm[k]['answer']==v['answer'] for k,v in values.items())
        get=lambda raw:parse_page_ids(raw,allowed) or allowed
        old_ids=get(stages['locate']['answer']);assert set(old_ids)==set(get(values['original']['answer'])),'Original locator changed its chosen pages'
        ids=get(values['compact']['answer']);same=set(ids)==set(old_ids)
        if same:ground=stages['ground']
        else:ground=reader.generate(PROMPTS['ground'],'Question: '+row['question'],[p for p in pages if p['id'] in ids],cap=320)[0]
        prefix=json.loads((SOURCE/'prefix/fit/q35'/(stem+'.json')).read_text())['draft'];answers={};solvers={}
        prior=json.loads((ROOT/'experiments/b177_role_boundary_pipeline/records/q35'/(stem+'.json')).read_text())
        for mode,text in [('compact',stages['text']['answer']),('compact_and_evidence_boundary',evidence_only(prior['text_stage']['boundary']['answer']))]:
            if same:
                raw=old['answer'] if mode=='compact' else prior['arms']['answer_bearing_only']['answer']
                answers[mode]=raw;solvers[mode]=dict(reused_identical_solver_inputs=True)
            else:
                user='Original question:\n'+row['question']+'\n\nDirect visual answer draft:\n'+prefix+'\n\nGrounded evidence note:\n'+ground['answer']+'\n\nTextual evidence note:\n'+text
                value=reader.generate(SOLVER,user,cap=512)[0];answers[mode]=answer(value['answer']);solvers[mode]=value
        atomic(dest,dict(id=row['id'],family='q35',source_group_id=row['source_group_id'],locate=values,old_ids=old_ids,new_ids=ids,
            identical_selected_pages=same,answers=answers,solvers=solvers,ground=ground,fit_only=True,confirmation_used=False,
            no_generated_rewrite_or_visual_pixel_change=True,all_locator_warmup_parity=True,
            scope='Paired actual LOCATE intervals; unchanged downstream nodes reused only when their complete inputs match. Full-DAG cost and independent QA remain untested.'))
        print(json.dumps(dict(id=row['id'],same_selected_pages=same)),flush=True)


if __name__=='__main__':main()
