"""Keep the strong draft; collect the value of four-role visual refinement."""
import argparse,hashlib,json,os,time
from pathlib import Path
from systems.b191_joint_first_value.collect import ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b139_shared_prefix_controller.run import PROMPTS,BASE_SYSTEM,parse_page_ids,answer
HERE=ROOT/'experiments/b194_joint_reuse_value'

def main():
    from systems.b138_state_aware_cascade.runner import Reader
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,required=True);a=p.parse_args();reader=None
    for split in ['fit','calibration']:
        for r in read(SOURCE/'splits'/split/'generation.jsonl')[a.shard_index::a.num_shards]:
            if time.time()>=float(os.environ.get('SLURM_JOB_END_TIME','inf'))-100:return
            name=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';dest=HERE/'states'/split/a.family/name
            state=json.loads(dest.read_text()) if dest.exists() else dict(id=r['id'],family=a.family,split=split,source_group_id=r['source_group_id'],stages={})
            if state.get('complete'):continue
            source=ROOT/'experiments/b191_joint_first_value/states'/split/a.family/name;prior=json.loads(source.read_text());draft=prior['joint_answer']
            pilot=ROOT/'experiments/b192_reuse_joint_draft/records'/a.family/name
            if split=='fit' and pilot.exists():state['stages']=json.loads(pilot.read_text())['stages'];state['pilot_exact_reuse']=True
            if a.family=='q35':
                bank=ROOT/'experiments'/('b159_native_refinement_value' if split=='fit' else 'b158_native_continuation_value')/'reference'/a.family/name;v=json.loads(bank.read_text());v=v['stages'] if split=='fit' else {x['stage']:x for x in v['reference']['trace']}
                for stage in ['search','locate','ground']:
                    if stage in state['stages']:assert state['stages'][stage]['answer']==v[stage]['answer']
                    state['stages'][stage]=v[stage]
                state['unchanged_roles_exact_cache_reuse']=True
            def call(stage,system,user,pages=None,cap=512):
                nonlocal reader
                if stage not in state['stages']:
                    if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
                    state['stages'][stage]=reader.generate(system,user,pages,cap=cap)[0];atomic(dest,state)
                return state['stages'][stage]['answer']
            search=call('search',PROMPTS['search'],'Original question: '+r['question'],cap=160)
            locate=call('locate',PROMPTS['locate'],'Original question: '+r['question']+'\nEvidence request: '+search,r['candidate_pages'],192)
            ids=parse_page_ids(locate,[p['id'] for p in r['candidate_pages']]) or [p['id'] for p in r['candidate_pages']]
            ground=call('ground',PROMPTS['ground'],'Question: '+r['question'],[p for p in r['candidate_pages'] if p['id'] in ids],320)
            solved=call('solve',BASE_SYSTEM,'Original question:\n'+r['question']+'\n\nDirect answer draft from images and supporting text:\n'+draft+'\n\nGrounded visual evidence note:\n'+ground)
            # reference_answer is a generated continuation candidate, never gold.
            state.update(joint_answer=draft,reference_answer=answer(solved),generation=prior['generation'],eligible=bool(draft.strip()),complete=True,confirmation_records_used=False,all_generation_caps_at_most512=True,selected_pages=ids,reference_used_by_generation=False,
                continuation_trace=[state['stages'][k] for k in ['search','locate','ground','solve']],cost_scope='FIT/CAL collection only; inherited/cold stage timings are forecasts, not serving-cost evidence.')
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.with_suffix('.npz').exists():os.link(source.with_suffix('.npz'),dest.with_suffix('.npz'))
            atomic(dest,state);print(json.dumps(dict(split=split,family=a.family,id=r['id'],completed=True)),flush=True)
if __name__=='__main__':main()
