"""Training-only pilot: retain joint draft through targeted visual refinement."""
import argparse,hashlib,json,os,time
from pathlib import Path
from systems.b191_joint_first_value.collect import ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b139_shared_prefix_controller.run import PROMPTS,BASE_SYSTEM,parse_page_ids,answer
HERE=ROOT/'experiments/b192_reuse_joint_draft'

def main():
    from systems.b138_state_aware_cascade.runner import Reader
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);a=p.parse_args()
    ids={json.loads(p.read_text())['id'] for p in (ROOT/'experiments/b183_joint_cheap_control/records'/a.family).glob('*.json')};assert len(ids)==32
    rows=[r for r in read(SOURCE/'splits/fit/generation.jsonl') if r['id'] in ids];assert len(rows)==32
    reader=None
    for r in sorted(rows,key=lambda r:r['id'])[a.shard_index::8]:
        if time.time()>=float(os.environ.get('SLURM_JOB_END_TIME','inf'))-90:return
        name=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';dest=HERE/'records'/a.family/name
        state=json.loads(dest.read_text()) if dest.exists() else dict(id=r['id'],family=a.family,split='fit',stages={},training_only=True)
        if 'answer' in state:continue
        prior=json.loads((ROOT/'experiments/b191_joint_first_value/states/fit'/a.family/name).read_text());draft=prior['joint_answer']
        if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
        def call(stage,system,user,pages=None,cap=512):
            if stage not in state['stages']:
                state['stages'][stage]=reader.generate(system,user,pages,cap=cap)[0];atomic(dest,state)
            return state['stages'][stage]['answer']
        search=call('search',PROMPTS['search'],'Original question: '+r['question'],cap=160)
        locate=call('locate',PROMPTS['locate'],'Original question: '+r['question']+'\nEvidence request: '+search,r['candidate_pages'],192)
        selected=parse_page_ids(locate,[p['id'] for p in r['candidate_pages']]) or [p['id'] for p in r['candidate_pages']]
        ground=call('ground',PROMPTS['ground'],'Question: '+r['question'],[p for p in r['candidate_pages'] if p['id'] in selected],320)
        solved=call('solve',BASE_SYSTEM,'Original question:\n'+r['question']+'\n\nDirect answer draft from images and supporting text:\n'+draft+'\n\nGrounded visual evidence note:\n'+ground)
        state.update(answer=answer(solved),joint_answer=draft,full_answer=prior['reference_answer'],selected_pages=selected,no_new_direct_or_text_call=True,reference_used_by_generation=False,cost_scope='Cached draft plus cold pilot stages; not a measured serving cost claim.');atomic(dest,state)
        print(json.dumps(dict(id=r['id'],family=a.family,completed=True)),flush=True)
if __name__=='__main__':main()
