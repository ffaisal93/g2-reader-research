"""Frozen prospective policy and all four static quality controls.

Actual adaptive and fully overlapped reference executions are counterbalanced.
Four static quality controls reuse only exact actor outputs after execution.
Fusion collection itself is not used as a latency baseline.
"""
import argparse,hashlib,json,os,time,socket
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b318_fresh_adaptive_confirmation.reserve import HERE
from systems.b139_shared_prefix_controller.run import context,PROMPTS,BASE_SYSTEM,parse_page_ids,answer
from systems.b104_visdom_reader.run_visdom import reader_prompt,GENERIC_QA_PROMPT,extract_sections,combine_prompt,final_answer

def prepare():
    native=read(HERE/'splits/confirmation/generation.jsonl');charts=read(HERE/'charts/generation.jsonl');assert len(native)==32 and len(charts)==16
    rows=[dict(r,curriculum='fresh_native' if i<32 else 'human_chart_train') for i,r in enumerate(native+charts)]
    assert all('reference_answer' not in r and 'answers' not in r for r in rows)
    write(HERE/'INPUTS.jsonl',rows)
    atomic(HERE/'COLLECTION_PROTOCOL.json',dict(questions=48,families=['q3','q35','gemma4_e4b'],policy='The same frozen B317/B313 observed source-adequacy cascade for every family.',controls=['joint','text','refined','fusion'],no_fitting_or_threshold_changes=True,all_four_static_controls=True,fusion='Matched aligned-input VisDoM style, not historical global text retrieval.',timing='Actual adaptive and fully parallel reference, two resident replicas, outcome-blind counterbalanced order. Include all work. Warmup/load excluded. Fusion not a timed baseline.',outputs_reused_only_for_exact_same_actor_input=True,confirmation_sources_never_used_in_training=True))

def collect(a):
    from systems.b317_shared_adaptive_serving.serve import Pair
    from systems.b292_trained_source_critic.data import HERE as CRITIC
    res=json.loads((HERE/'RESERVATION.json').read_text());assert hashlib.sha256((ROOT/'experiments/b317_shared_adaptive_serving/FROZEN.json').read_bytes()).hexdigest()==res['frozen_policy_sha256']
    rows=read(HERE/'INPUTS.jsonl');assigned=rows[a.shard_index::a.num_shards];folder=HERE/'records'/a.family
    if all((folder/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists() and json.loads((folder/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text()).get('complete') for r in assigned):return
    pair=Pair(a.family,a.model);split=json.loads((CRITIC/'CALIBRATION_SPLIT.json').read_text());warm=next(r for r in read(CRITIC/'data'/(a.family+'.jsonl')) if r['id'] in split['selection_ids'])
    for mode in ['reference','adaptive']:pair.execute({k:warm[k] for k in ['question','candidate_pages','policy_chunks']},mode)
    for r in assigned:
        dest=folder/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json');v=json.loads(dest.read_text()) if dest.exists() else dict(id=r['id'],family=a.family,input_sha256=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest(),answers={},stages={},complete=False)
        assert v['input_sha256']==hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()
        if v['complete']:continue
        if any(k in v for k in ['reference','adaptive']) and not all(k in v for k in ['reference','adaptive']):
            previous=next(v[k] for k in ['reference','adaptive'] if k in v)
            if previous.get('job')!=os.environ.get('SLURM_JOB_ID'):
                # An allocation-end partial pair is not a matched timing.
                # Preserve its acquisition work, then repeat BOTH modes.
                v.setdefault('allocation_interrupted_attempts',[]).append({k:v.pop(k) for k in ['reference','adaptive'] if k in v});atomic(dest,v)
        def deadline():return time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-90
        if deadline():break
        online={k:r[k] for k in ['question','candidate_pages','policy_chunks']}
        order=['reference','adaptive'] if int(hashlib.sha256(r['id'].encode()).hexdigest(),16)%2==0 else ['adaptive','reference'];v['order']=order
        for mode in order:
            if mode in v:continue
            if deadline():break
            actual=pair.execute(online,mode)
            for t in actual['trace']:t.pop('hidden',None)
            v[mode]=actual;v[mode]['host']=socket.gethostname();v[mode]['job']=os.environ.get('SLURM_JOB_ID');atomic(dest,v)
        if not all(k in v for k in ['adaptive','reference']):break
        policy=v['adaptive'];ref={t['stage']:t['answer'] for t in v['reference']['trace']};checks={t['stage']:t['answer']==ref[t['stage']] for t in policy['trace'] if t['stage'] in ref};assert all(checks.values()),checks;v['checks']=checks
        v['answers'].update(adaptive=policy['answer'],joint=ref['joint'],text=next(t['answer'] for t in policy['trace'] if t['stage']=='text'),refined=v['reference']['answer']);atomic(dest,v)
        def call(stage,user,pages=None,system=BASE_SYSTEM,cap=512,device=1):
            if stage not in v['stages']:
                if deadline():raise TimeoutError('Read-only allocation tail; leave absent stage for exact resumption')
                v['stages'][stage]=pair.call(device,stage,system,user,pages,cap);atomic(dest,v)
            return v['stages'][stage]['answer']
        try:
            visual=call('visual',reader_prompt(r['question'],GENERIC_QA_PROMPT,'visual'),r['candidate_pages'],system='',device=0)
            text=call('fusion_text',reader_prompt(r['question'],GENERIC_QA_PROMPT,'text',context(r['policy_chunks'])),system='')
            fused=call('fusion',combine_prompt(r['question'],extract_sections(visual),extract_sections(text)),system='');v['answers']['fusion']=final_answer(fused).strip();v.update(complete=True,no_reference_seen_by_generation=True,no_new_policy_selection=True,actual_timing_only_for_adaptive_and_reference=True,no_graph_replay=True);assert v['answers']['adaptive']==v['answers'][['joint','text','refined'][v['adaptive']['route']]];atomic(dest,v);print(json.dumps(dict(family=a.family,id=r['id'],complete=True)),flush=True)
        except TimeoutError:break
    pair.pool.shutdown()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','collect']);p.add_argument('--family');p.add_argument('--model');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=16);a=p.parse_args();prepare() if a.phase=='prepare' else collect(a)
