"""FIT32 controls: retrieval top1/top2 focus and smaller full-coverage groups."""
import argparse,hashlib,json,os,time
from pathlib import Path
from systems.b191_joint_first_value.collect import ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b139_shared_prefix_controller.run import PROMPTS,BASE_SYSTEM,answer
HERE=ROOT/'experiments/b209_calibrated_page_budget'

def main():
    from systems.b138_state_aware_cascade.runner import Reader
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();reader=None
    profile=json.loads((HERE/'FIT_SELECTED_PROFILE.json').read_text())['profile']; k=profile[a.family]['pages']; rows=read(SOURCE/'splits/calibration/generation.jsonl'); assert len(rows)==128
    for row in sorted(rows,key=lambda r:r['id'])[a.shard_index::a.num_shards]:
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-120:return
        name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'records'/a.family/name;value=json.loads(dest.read_text()) if dest.exists() else dict(id=row['id'],family=a.family,arms={},calibration_only=True)
        if len(value['arms'])==1:continue
        old=json.loads((ROOT/'experiments/b194_joint_reuse_value/states/calibration'/a.family/name).read_text());draft=old['joint_answer'];value.update(joint_answer=draft,four_role_answer=old['reference_answer'])
        
        pages=row['candidate_pages']; chosen=pages[:k]; choices=[('selected',[chosen])]
        if [p['id'] for p in chosen]==old['selected_pages']:
            value['arms']['selected']=dict(answer=old['reference_answer'],exact_role_input_reuse=True,groups=[[p['id'] for p in chosen]],ground_and_solver_prompts_unchanged=True);atomic(dest,value);continue
        if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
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
                total_pipeline_calls=2+len(groups),total_image_presentations=5+sum(map(len,groups)),pipeline_max_output_tokens=512+320*len(groups)+512,
                original_five_call_pipeline_max_output_tokens=1696,actual_parallel_cost_not_measured=True)
            atomic(dest,value)
        print(json.dumps(dict(id=row['id'],family=a.family,completed=True)),flush=True)

if __name__=='__main__':main()
