"""Actual SCOPE execution and matched baselines; no reference in student input."""
import argparse,hashlib,json,os,socket,time,itertools,random
from systems.b322_scope_fullbenchmark.data import HERE,ROOT,read,atomic,sha,ARMS
from systems.b139_shared_prefix_controller.run import context,PROMPTS,BASE_SYSTEM,parse_page_ids,answer
from systems.b138_state_aware_cascade.runner import DIRECT
from systems.b183_joint_cheap_control.run import BASE
from systems.b104_visdom_reader.run_visdom import reader_prompt,GENERIC_QA_PROMPT,extract_sections,combine_prompt,final_answer

def main(a):
    import systems.b317_shared_adaptive_serving.serve as base
    from systems.b319_lazy_search_serving.serve import Pair
    base.HERE=HERE
    frozen=json.loads((HERE/'FROZEN.json').read_text());assert sha(HERE/'INPUTS.jsonl')==frozen['inputs_sha256']
    amendment=HERE/'TIMING_METADATA_AMENDMENT.json';allowed=json.loads(amendment.read_text())['code_sha256'] if amendment.exists() else {}
    for filename,expected in frozen['code_sha256'].items():
        actual=sha(ROOT/filename)
        assert actual==expected or (filename in allowed and allowed[filename]['old']==expected and allowed[filename]['new']==actual),('Frozen code changed without recorded metadata-only amendment',filename)
    rows=read(HERE/'INPUTS.jsonl');rows=rows[:a.limit] if a.limit else rows;rows=rows[a.shard_index::a.num_shards];folder=HERE/'records'/a.family;panel=set(json.loads((HERE/'COST_PANEL.json').read_text())['ids'])
    def path(r):return folder/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')
    if all(path(r).exists() and json.loads(path(r).read_text()).get('complete') for r in rows):return
    pair=Pair(a.family,a.model)
    # Warmup comes solely from existing public train/dev calibration inputs.
    split=json.loads((ROOT/'experiments/b292_trained_source_critic/CALIBRATION_SPLIT.json').read_text())
    warm=next(r for r in read(ROOT/'experiments/b292_trained_source_critic/data'/(a.family+'.jsonl')) if r['id'] in split['selection_ids'])
    for mode in ['reference','joint','adaptive']:pair.execute({k:warm[k] for k in ['question','candidate_pages','policy_chunks']},mode)
    def fusion_execute(row,cap):
        start=time.perf_counter()
        vf=pair.pool.submit(pair.call,0,'visdom_visual','',reader_prompt(row['question'],GENERIC_QA_PROMPT,'visual'),row['candidate_pages'],512)
        tf=pair.pool.submit(pair.call,1,'visdom_text','',reader_prompt(row['question'],GENERIC_QA_PROMPT,'text',context(row['policy_chunks'])),None,512)
        vr,tr=vf.result(),tf.result();fused=pair.call(1,'fusion' if cap==512 else 'fusion1000','',combine_prompt(row['question'],extract_sections(vr['answer']),extract_sections(tr['answer'])),None,cap);trace=[vr,tr,fused]
        return dict(answer=final_answer(fused['answer']).strip(),trace=trace,wall_seconds=time.perf_counter()-start,gpu_seconds=sum(t['generation_gpu_seconds'] for t in trace),parallel_visual_and_text_readers=True)
    for r in rows:
        dest=path(r);identity=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()
        v=json.loads(dest.read_text()) if dest.exists() else dict(id=r['id'],family=a.family,dataset=r['dataset'],input_sha256=identity,stages={},answers={},complete=False)
        assert v['input_sha256']==identity
        if v['complete']:continue
        def deadline():return time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-90
        if deadline():break
        online={k:r[k] for k in ['question','candidate_pages','policy_chunks']}
        modes=['adaptive','reference','joint','fusion','fusion1000'] if r['id'] in panel else ['adaptive','reference','joint'] if a.limit else ['adaptive']
        random.Random('scope-order322'+r['id']).shuffle(modes)
        if len(modes)>1 and v.get('modes') and len(v['modes'])<len(modes) and v.get('measurement_job')!=os.environ.get('SLURM_JOB_ID'):
            v.setdefault('interrupted_acquisitions',[]).append(dict(modes=v.pop('modes'),job=v.get('measurement_job'),host=v.get('host')))
        # Upgrade intact old timing windows BEFORE replacing the collector host.
        # A new job may only be completing unrelated offline quality controls.
        for actual in v.get('modes',{}).values():
            actual.setdefault('host',v.get('host'));actual.setdefault('job',v.get('measurement_job'))
        v.setdefault('modes',{});v['mode_order']=modes;v['measurement_job']=os.environ.get('SLURM_JOB_ID');v['host']=socket.gethostname()
        for mode in modes:
            if mode in v['modes']:continue
            if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-180:break
            actual=fusion_execute(online,512 if mode=='fusion' else 1000) if mode in ['fusion','fusion1000'] else pair.execute(online,mode)
            actual.update(host=socket.gethostname(),job=os.environ.get('SLURM_JOB_ID'))
            for t in actual['trace']:t.pop('hidden',None)
            v['modes'][mode]=actual;atomic(dest,v)
        if any(mode not in v['modes'] for mode in modes):break
        adaptive=v['modes']['adaptive'];stages={t['stage']:t for t in adaptive['trace'] if not t['stage'].startswith('critic_')};checks={}
        if 'reference' in v['modes']:
            ref={t['stage']:t for t in v['modes']['reference']['trace']}
            checks.update({k:stages[k]['answer']==ref[k]['answer'] for k in stages if k in ref})
            checks['joint_standalone']=v['modes']['joint']['answer']==ref['joint']['answer']
            for k,t in ref.items():stages.setdefault(k,t)
        for k,t in stages.items():v['stages'].setdefault(k,t)
        for mode in ['fusion','fusion1000']:
            if mode in v['modes']:
                for t in v['modes'][mode]['trace']:v['stages'].setdefault(t['stage'],t)
        assert all(checks.values()),dict(id=r['id'],checks=checks)
        v['answers'].update(scope=adaptive['answer'],joint=stages['joint']['answer'],text=stages['text']['answer']);v['checks']=checks;atomic(dest,v)
        def call(stage,user,pages=None,system=BASE_SYSTEM,cap=512,device=1):
            if stage not in v['stages']:
                if deadline():raise TimeoutError('Allocation guard: leave absent stages resumable.')
                v['stages'][stage]=pair.call(device,stage,system,user,pages,cap);atomic(dest,v)
            return v['stages'][stage]['answer']
        try:
            # Quality controls reuse identical already-executed role inputs.
            search=call('search','Original question: '+r['question'],system=PROMPTS['search'],cap=160)
            locate=call('locate','Original question: '+r['question']+'\nEvidence request: '+search,r['candidate_pages'],system=PROMPTS['locate'],cap=192)
            ids=parse_page_ids(locate,[p['id'] for p in r['candidate_pages']]) or [p['id'] for p in r['candidate_pages']]
            ground=call('ground','Question: '+r['question'],[p for p in r['candidate_pages'] if p['id'] in ids],system=PROMPTS['ground'],cap=320)
            solved=call('solve','Original question:\n'+r['question']+'\n\nDirect answer draft from images and supporting text:\n'+v['answers']['joint']+'\n\nGrounded visual evidence note:\n'+ground)
            v['answers']['refined']=answer(solved) or v['answers']['joint']
            visual=call('visual_rag','Question: '+r['question'],r['candidate_pages'],system=DIRECT,cap=256,device=0);v['answers']['visual_rag']=visual
            v['answers']['text_rag']=call('text_rag','Question: '+r['question']+'\n\nRetrieved supporting text chunks:\n'+context(r['policy_chunks']),system=BASE,cap=256)
            b116=call('b116_solve','Original question:\n'+r['question']+'\n\nDirect visual answer draft:\n'+visual+'\n\nGrounded evidence note:\n'+ground)
            v['answers']['b116_visual']=answer(b116) or visual
            vr=call('visdom_visual',reader_prompt(r['question'],GENERIC_QA_PROMPT,'visual'),r['candidate_pages'],system='',device=0)
            tr=call('visdom_text',reader_prompt(r['question'],GENERIC_QA_PROMPT,'text',context(r['policy_chunks'])),system='')
            fused=combine_prompt(r['question'],extract_sections(vr),extract_sections(tr))
            for label,cap in [('fusion',512),('fusion1000',1000)]:v['answers'][label]=final_answer(call(label,fused,system='',cap=cap)).strip()
            assert set(v['answers'])==set(ARMS)
            assert v['answers']['scope']==v['answers'][['joint','text','refined'][adaptive['route']]]
            v.update(complete=True,no_reference_seen_by_student=True,all_source_checks_actual=True,no_online_teacher=True,graphs_enabled=False,quality_only_controls_not_timed_as_full_service=True,actual_paired_cost=r['id'] in panel,cold_load_and_warmup_excluded=True)
            atomic(dest,v);print(json.dumps(dict(id=r['id'],family=a.family,complete=True,route=adaptive['route'],expanded=adaptive['refinement_executed'])),flush=True)
        except TimeoutError:break
    pair.pool.shutdown()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=24);p.add_argument('--limit',type=int,default=0);main(p.parse_args())
