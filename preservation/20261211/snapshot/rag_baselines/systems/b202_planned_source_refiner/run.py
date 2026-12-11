"""One precise ablation: add existing SEARCH to the same source editor.

No LOCATE, no separately generated GROUND note, no new selector or verifier.
The old no-SEARCH source editor remains an exact cached quality control.
"""
import argparse,hashlib,json,os,time
from systems.b191_joint_first_value.collect import ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b139_shared_prefix_controller.run import context,answer,PROMPTS,BASE_SYSTEM
from systems.b195_direct_source_editor.run import SOURCE_SYSTEM
HERE=ROOT/'experiments/b202_planned_source_refiner'

def main():
    from systems.b138_state_aware_cascade.runner import Reader
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();reader=None
    ids={json.loads(p.read_text())['id'] for p in (ROOT/'experiments/b183_joint_cheap_control/records'/a.family).glob('*.json')};assert len(ids)==32
    rows=[r for r in read(SOURCE/'splits/fit/generation.jsonl') if r['id'] in ids];assert len(rows)==32
    for r in sorted(rows,key=lambda r:r['id'])[a.shard_index::a.num_shards]:
        if time.time()>=float(os.environ.get('SLURM_JOB_END_TIME','inf'))-90:return
        name=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';dest=HERE/'records'/a.family/name
        value=json.loads(dest.read_text()) if dest.exists() else dict(id=r['id'],family=a.family,arms={})
        if len(value['arms'])==3:continue
        old=json.loads((ROOT/'experiments/b194_joint_reuse_value/states/fit'/a.family/name).read_text());draft=old['joint_answer'];search=old['continuation_trace'][0]['answer']
        user='Original question:\n'+r['question']+'\n\nDirect answer draft:\n'+draft+'\n\nRetrieved supporting source text:\n'+context(r['policy_chunks'])
        user+='\n\nEvidence request from the search planner (guidance, not evidence):\n'+search
        if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
        value.update(joint_answer=draft,four_role_answer=old['reference_answer'],search=search,training_only=True,
            actual_online_cost_not_measured=True,search_would_be_charged_in_end_to_end_runtime=True)
        if 'planned_source_editor' not in value['arms']:
            generation=reader.generate(SOURCE_SYSTEM,user,r['candidate_pages'],cap=512)[0]
            value['arms']['planned_source_editor']=dict(answer=answer(generation['answer']),generation=generation,raw=generation['answer'],
                change_vs_b195='Append exact cached SEARCH as guidance; all original inputs/system/cap unchanged.')
            atomic(dest,value)
        for arm,with_plan in [('all_pages_ground',False),('planned_all_pages_ground',True)]:
            if arm in value['arms']:continue
            ground_user='Question: '+r['question']
            if with_plan:ground_user+='\nEvidence request (guidance, not evidence): '+search
            ground=reader.generate(PROMPTS['ground'],ground_user,r['candidate_pages'],cap=320)[0]
            solver_user='Original question:\n'+r['question']+'\n\nDirect answer draft from images and supporting text:\n'+draft+'\n\nGrounded visual evidence note:\n'+ground['answer']
            solve=reader.generate(BASE_SYSTEM,solver_user,cap=512)[0]
            value['arms'][arm]=dict(answer=answer(solve['answer']),ground=ground,generation=solve,
                change_vs_four_role='Drop LOCATE; inspect all five retrieved pages; '+('append cached SEARCH to GROUND.' if with_plan else 'otherwise preserve exact GROUND and SOLVE prompts.'))
            if not with_plan and len(old['selected_pages'])==5:
                value['arms'][arm].update(original_locate_already_selected_all_five=True,
                    raw_ground_parity=ground['answer']==old['continuation_trace'][2]['answer'],
                    parsed_final_answer_parity=answer(solve['answer'])==old['reference_answer'])
            atomic(dest,value)
        print(json.dumps(dict(id=r['id'],family=a.family,completed=True)),flush=True)

if __name__=='__main__':main()
