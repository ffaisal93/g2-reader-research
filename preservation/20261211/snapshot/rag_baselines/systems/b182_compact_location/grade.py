"""Exact-answer grade reuse and method-blind assessment for bounded FIT pilots."""
import argparse,json,os
import numpy as np
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
from systems.b160_answer_first_pilot.run import ROOT,SOURCE
KEYS=['correct','factually_correct','complete']

def setup(kind):
    if kind in ['locator','userlocator']:return ROOT/'experiments'/('b182_compact_location' if kind=='locator' else 'b185_user_compact_location'),['q35'],['original','compact','compact_and_evidence_boundary']
    return ROOT/'experiments/b183_joint_cheap_control',['q3','q35','gemma4_e4b'],['original','direct_visual_512','joint_global_visual_priority','joint_aligned_visual_priority','joint_global_balanced']

def prepare(kind):
    here,families,arms=setup(kind);gold={r['question_id']:r for r in read(SOURCE/'splits/fit/diagnostic.jsonl')};jobs={};mapping={}
    for family in families:
        paths=list((here/'records'/family).glob('*.json'));assert len(paths)==32,(family,len(paths))
        for p in paths:
            r=json.loads(p.read_text());old=json.loads((ROOT/'experiments/b177_role_boundary_pipeline/records'/family/p.name).read_text())
            answers={'original':old['arms']['original']['answer']}
            answers.update(r['answers'] if kind!='joint' else {k:v['answer'] for k,v in r['arms'].items()})
            assert set(answers)==set(arms)
            for arm,text in answers.items():
                uid=key(r['id'],text);g=gold[r['id']];jobs[uid]=dict(uid=uid,id=r['id'],question=g['question'],reference=g['reference_answer'],draft=text)
                mapping[family+'::'+arm+'::'+r['id']]=uid
    banks=[SOURCE/'teacher/primary']+[ROOT/'experiments'/name/'teacher/primary' for name in ['b177_role_boundary_pipeline','b181_answer_evidence_boundary','b159_native_refinement_value','b164_cheap_first_native']]
    reused=0
    for uid in jobs:
        dest=here/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        for bank in banks:
            old=bank/(uid+'.json')
            if old.exists():
                if not dest.exists():os.link(old,dest)
                reused+=1;break
    write(here/'teacher/primary_inputs.jsonl',sorted(jobs.values(),key=lambda r:r['uid']));write(here/'teacher/support_inputs.jsonl',[])
    atomic(here/'teacher/MAP.json',mapping);atomic(here/'teacher/PREPARATION.json',dict(fit_only=True,method_blind=True,unique_candidates=len(jobs),exact_answer_grade_reuse=reused,confirmation_used=False))

def report(kind):
    here,families,arms=setup(kind);mapping=json.loads((here/'teacher/MAP.json').read_text());models={}
    for family in families:
        rows=[json.loads(p.read_text()) for p in sorted((here/'records'/family).glob('*.json'))];assert len(rows)==32
        vectors={};scores={}
        for arm in arms:
            values=[]
            for r in rows:
                j=json.loads((here/'teacher/primary'/(mapping[family+'::'+arm+'::'+r['id']]+'.json')).read_text())['judge'];values.append([int(j[k]) for k in KEYS])
            vectors[arm]=np.asarray(values);scores[arm]=dict(zip(['strict','factual','complete'],(100*vectors[arm].mean(0)).tolist()))
        deltas={arm:dict(delta_counts=(v-vectors['original']).sum(0).tolist(),gains=(v>vectors['original']).sum(0).tolist(),harms=(v<vectors['original']).sum(0).tolist()) for arm,v in vectors.items() if arm!='original'}
        if kind!='joint':
            cost={k:float(np.mean([r['locate'][k]['generation_gpu_seconds'] for r in rows])) for k in ['original','compact']}
            extra=dict(identical_selected_page_sets=sum(r['identical_selected_pages'] for r in rows),paired_locator_mean_gpu_seconds=cost,locator_gpu_saving_percent=100*(1-cost['compact']/cost['original']))
        else:extra=dict(single_call_mean_gpu_seconds={arm:float(np.mean([r['arms'][arm]['generation_gpu_seconds'] for r in rows])) for arm in arms if arm!='original'})
        models[family]=dict(scores=scores,paired_quality=deltas,**extra)
    atomic(here/'RESULTS.json',dict(models=models,fit_only=True,confirmation_used=False,whole_program_confirmation_still_required=True,verified_cost_and_quality_success=False))

def main(kind):
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);a=p.parse_args()
    if a.phase=='prepare':prepare(kind)
    elif a.phase=='report':report(kind)
    else:
        import systems.b164_cheap_first_native.grade as shared
        shared.HERE=setup(kind)[0];shared.judge(a)
if __name__=='__main__':main('locator')
