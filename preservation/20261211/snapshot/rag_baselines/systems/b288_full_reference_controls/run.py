"""Internal TRAIN-validation full-planning controls for the adequacy screen."""
import argparse,hashlib,json,os,time
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
HERE=ROOT/'experiments/b288_full_reference_controls'
ACTORS=ROOT/'experiments/b286_representative_training_actors'

def prepare():
    selected={r['id'] for r in read(ROOT/'experiments/b287_adequacy_cascade/SPLIT.jsonl') if r['split']=='validation'};rows=[r for r in read(ACTORS/'INPUTS.jsonl') if r['id'] in selected];assert len(rows)==128;write(HERE/'INPUTS.jsonl',rows);write(HERE/'DIAGNOSTIC.jsonl',[r for r in read(ACTORS/'DIAGNOSTIC.jsonl') if r['question_id'] in selected]);atomic(HERE/'PROTOCOL.json',dict(questions=128,internal_training_validation_only=True,no_calibration_or_eval_records=True,purpose='Do not mistake beating a one-call actor for maintaining full planning quality. Measure the unchanged reference on the same internal validation inputs.',native_qwen_full_controls_reused_exact=True,caps=dict(search=160,locate=192,ground=320,solve=512),no_reference_in_reader_calls=True))

def collect(args):
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b139_shared_prefix_controller.run import PROMPTS,BASE_SYSTEM,parse_page_ids,answer
    rows=read(HERE/'INPUTS.jsonl')[args.shard_index::args.num_shards];reader=None
    while time.time()<float(os.environ.get('SLURM_JOB_END_TIME','inf'))-35:
        incomplete=0;progress=0
        for r in rows:
            stem=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';dest=HERE/'records'/args.family/stem;v=json.loads(dest.read_text()) if dest.exists() else dict(id=r['id'],family=args.family,stages={},complete=False)
            if v['complete']:continue
            incomplete+=1
            if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-35:return
            parent=ACTORS/'records'/args.family/stem
            if not parent.exists():continue
            a=json.loads(parent.read_text())
            if 'joint' not in a['arms']:continue
            draft=a['arms']['joint']['answer'];bank=ROOT/'experiments/b194_joint_reuse_value/states/fit'/args.family/stem
            if r['curriculum']=='native_fit' and bank.exists():
                old=json.loads(bank.read_text());assert old['joint_answer']==draft;v.update(stages=old['stages'],answer=old['reference_answer'] or draft,complete=True,exact_existing_control_reused=True,joint_generation=a['arms']['joint']);atomic(dest,v);progress+=1;continue
            def call(stage,system,user,pages=None,cap=512):
                nonlocal reader
                if stage not in v['stages']:
                    if reader is None:reader=Reader(args.family,args.model)
                    v['stages'][stage]=reader.generate(system,user,pages,cap=cap)[0];atomic(dest,v)
                return v['stages'][stage]['answer']
            search=call('search',PROMPTS['search'],'Original question: '+r['question'],cap=160);locate=call('locate',PROMPTS['locate'],'Original question: '+r['question']+'\nEvidence request: '+search,r['candidate_pages'],192);ids=parse_page_ids(locate,[p['id'] for p in r['candidate_pages']]) or [p['id'] for p in r['candidate_pages']];ground=call('ground',PROMPTS['ground'],'Question: '+r['question'],[p for p in r['candidate_pages'] if p['id'] in ids],320);solved=call('solve',BASE_SYSTEM,'Original question:\n'+r['question']+'\n\nDirect answer draft from images and supporting text:\n'+draft+'\n\nGrounded visual evidence note:\n'+ground);parsed=answer(solved);v.update(answer=parsed or draft,empty_full_falls_back=not bool(parsed),selected_pages=ids,joint_generation=a['arms']['joint'],complete=True,no_reference_seen=True,not_warm_serving=True);atomic(dest,v);progress+=1
        if not incomplete:return
        if not progress:time.sleep(3)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','collect']);p.add_argument('--family');p.add_argument('--model');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=16);a=p.parse_args();prepare() if a.phase=='prepare' else collect(a)
