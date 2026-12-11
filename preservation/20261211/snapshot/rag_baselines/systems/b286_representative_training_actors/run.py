"""Unconditioned TRAIN actors for extraction/adequacy control.

The prior native64 diagnostic selected questions with a Qwen draft failure.
It is unsuitable as the only population for a deployment success/exit prior.
Collect all512 native FIT questions plus128 human TRAIN charts, never CAL/EVAL.
"""
import argparse,hashlib,json,os,time
import numpy as np
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
HERE=ROOT/'experiments/b286_representative_training_actors'
NATIVE=ROOT/'experiments/b156_native_source_clean_policy'
CHART=ROOT/'experiments/b283_human_chart_expert_rollouts'
FAMILIES=['q3','q35','gemma4_e4b']

def prepare():
    native=read(NATIVE/'splits/fit/generation.jsonl');charts=read(CHART/'INPUTS.jsonl');assert len(native)==512 and len(charts)==128
    rows=[dict(r,curriculum='native_fit') for r in native]+[dict(r,curriculum='human_chart_train') for r in charts]
    assert len({r['id'] for r in rows})==640 and all(not {'reference','reference_answer','answer','gold_answer'}&r.keys() for r in rows)
    write(HERE/'INPUTS.jsonl',rows);write(HERE/'DIAGNOSTIC.jsonl',read(NATIVE/'splits/fit/diagnostic.jsonl')+read(CHART/'DIAGNOSTIC.jsonl'))
    atomic(HERE/'PROTOCOL.json',dict(questions=640,native_fit=512,human_chart_train=128,no_failure_conditioning=True,no_calibration_or_eval_records=True,actors=dict(text='BASE question plus actual scoped passages, no images',joint='VISUAL_PRIORITY same question/passages plus actual pages'),caps=512,thinking=False,text_features='Unchanged Reader same-pass final norm prompt/last/mean and uncertainty; no extra critique query.',joint_qwen_native_exact_existing_cache=True,labels='Unchanged offline primary rubric; known limitations remain. No teacher online.',purpose='Representative actual actor outcomes and absolute cheap-answer adequacy, before another controller. Prior hard64 is not a deployment prior.',internal_cv_caution='Native FIT evidence-connected component contains487/512 questions. Target-paper GroupCV would still share some retrieved distractors and must not be called full evidence-source-disjoint. Final future confirmation must use an independent source pool.',not_a_serving_or_quality_win=True))

def collect(args):
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b183_joint_cheap_control.run import BASE,VISUAL_PRIORITY
    from systems.b139_shared_prefix_controller.run import context
    rows=read(HERE/'INPUTS.jsonl')[args.shard_index::args.num_shards];reader=None
    for r in rows:
        name=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';dest=HERE/'records'/args.family/name
        value=json.loads(dest.read_text()) if dest.exists() else dict(id=r['id'],family=args.family,arms={},complete=False)
        if value.get('complete'):continue
        def call(system,pages,features=False):
            nonlocal reader
            if reader is None:reader=Reader(args.family,args.model)
            user='Question: '+r['question']+'\n\nRetrieved supporting text chunks:\n'+context(r['policy_chunks'])
            return reader.generate(system,user,pages,cap=512,features=features)
        if 'text' not in value['arms']:
            if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-30:return
            generation,h,u=call(BASE,None,True);assert np.isfinite(h).all() and np.isfinite(u).all();dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.with_suffix('.npz.tmp').open('wb') as stream:np.savez(stream,hidden=h,uncertainty=np.asarray(u))
            dest.with_suffix('.npz.tmp').replace(dest.with_suffix('.npz'));value['arms']['text']=generation
            previous=CHART/'records'/args.family/name
            if r['curriculum']=='human_chart_train':assert generation['answer']==json.loads(previous.read_text())['arms']['text']['answer'],'Same-pass extraction altered chart text actor'
            value['text_features_sha256']=hashlib.sha256(dest.with_suffix('.npz').read_bytes()).hexdigest();atomic(dest,value)
        if 'joint' not in value['arms']:
            bank=ROOT/'experiments/b194_joint_reuse_value/states/fit'/args.family/name
            if r['curriculum']=='native_fit' and bank.exists():
                old=json.loads(bank.read_text());value['arms']['joint']=old['generation'];assert old['joint_answer']==old['generation']['answer'];value['joint_cached_exact']=True
            else:
                if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-30:return
                value['arms']['joint']=call(VISUAL_PRIORITY,r['candidate_pages'])[0]
        value.update(complete=True,no_gold_in_reader=True,no_teacher_online=True,not_warm_serving_timings=True);atomic(dest,value);print(json.dumps(dict(id=r['id'],family=args.family,complete=True)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','collect']);p.add_argument('--family');p.add_argument('--model');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=32);a=p.parse_args();prepare() if a.phase=='prepare' else collect(a)
