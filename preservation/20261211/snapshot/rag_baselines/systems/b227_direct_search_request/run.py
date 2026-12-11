"""FIT32 controls: retrieval top1/top2 focus and smaller full-coverage groups."""
import argparse,hashlib,json,os,time
from pathlib import Path
from systems.b191_joint_first_value.collect import ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b139_shared_prefix_controller.run import PROMPTS,BASE_SYSTEM,answer,parse_page_ids
HERE=ROOT/'experiments/b227_direct_search_request'

def main():
    from systems.b138_state_aware_cascade.runner import Reader
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();reader=None
    ids={json.loads(p.read_text())['id'] for p in (ROOT/'experiments/b183_joint_cheap_control/records'/a.family).glob('*.json')};rows=[r for r in read(SOURCE/'splits/fit/generation.jsonl') if r['id'] in ids];assert len(rows)==32
    for row in sorted(rows,key=lambda r:r['id'])[a.shard_index::a.num_shards]:
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-120:return
        name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'records'/a.family/name;value=json.loads(dest.read_text()) if dest.exists() else dict(id=row['id'],family=a.family,arms={},training_only=True)
        if len(value['arms'])==1:continue
        old=json.loads((ROOT/'experiments/b194_joint_reuse_value/states/fit'/a.family/name).read_text());draft=old['joint_answer'];value.update(joint_answer=draft,four_role_answer=old['reference_answer'])
        if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
        pages=row['candidate_pages']; search=reader.generate('Rephrase the supplied question as one direct evidence request. Output the rewritten request itself, and nothing else. Retain all names, constraints, comparisons, and requested parts. If the question is already clear, copy it. Do not explain the rewriting process or answer the question.','Original question: '+row['question'],cap=160)[0];value['search']=search; location=reader.generate(PROMPTS['locate'],'Original question: '+row['question']+'\nEvidence request: '+search['answer'],pages,192)[0]; ids=parse_page_ids(location['answer'],[p['id'] for p in pages]) or [p['id'] for p in pages]; choices=[('direct_locate',[[p for p in pages if p['id'] in ids]])]; value['location']=location; value['selected_pages']=ids
        if {p['id'] for p in pages if p['id'] in ids}==set(old['selected_pages']):
            value['arms']['direct_locate']=dict(answer=old['reference_answer'],exact_ground_solver_input_reuse=True,selected_pages=ids);atomic(dest,value);continue
        for arm,groups in choices:
            if arm in value['arms']:continue
            notes=[];traces=[]
            for group in groups:
                generation=reader.generate(PROMPTS['ground'],'Question: '+row['question'],group,320)[0];notes.append(generation['answer']);traces.append(generation)
            note=notes[0] if len(notes)==1 else '\n\n'.join('Grounded note from '+','.join(p['id'] for p in group)+':\n'+text for group,text in zip(groups,notes))
            user='Original question:\n'+row['question']+'\n\nDirect answer draft from images and supporting text:\n'+draft+'\n\nGrounded visual evidence note:\n'+note
            solve=reader.generate(BASE_SYSTEM,user,cap=512)[0]
            value['arms'][arm]=dict(answer=answer(solve['answer']),grounding=traces,solver=solve,groups=[[p['id'] for p in group] for group in groups],
                ground_and_solver_prompts_unchanged=True,ground_max_tokens_each=320,solver_max_tokens=512,
                total_pipeline_calls=3+len(groups),total_image_presentations=10+sum(map(len,groups)),pipeline_max_output_tokens=512+192+320*len(groups)+512,
                original_five_call_pipeline_max_output_tokens=1696,actual_parallel_cost_not_measured=True)
            atomic(dest,value)
        print(json.dumps(dict(id=row['id'],family=a.family,completed=True)),flush=True)

if __name__=='__main__':main()
