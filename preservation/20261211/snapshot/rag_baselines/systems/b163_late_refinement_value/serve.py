"""Development-only real value-probe measurement; fresh confirmation is locked."""
import argparse,hashlib,json,time,os,random
from pathlib import Path
from systems.b159_native_refinement_value.collect import ROOT,HERE as PREVIOUS,SOURCE
from systems.b163_late_refinement_value.train import HERE
from systems.b156_native_source_clean_policy.native import read
from systems.b156_native_source_clean_policy.runtime import execute
from systems.b163_late_refinement_value.runtime import EarlyPair
from systems.b139_shared_prefix_controller.run import bm,atomic,context,DIRECT
from systems.b136_text_only_rag.run import SYSTEM as TEXT

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model');p.add_argument('--gpus',required=True)
    p.add_argument('--split',required=True,choices=['calibration']);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,required=True)
    a=p.parse_args();folder=SOURCE/'splits'/a.split
    if a.split=='confirmation':
        frozen=json.loads((HERE/'frozen/FINAL_FREEZE.json').read_text())
        for path,digest in frozen['serving_artifact_sha256'].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,('Changed after freeze',path)
        for path,digest in frozen['native_data_sha256'].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,('Native data changed after freeze',path)
        assert hashlib.sha256((folder/'generation.jsonl').read_bytes()).hexdigest()==frozen['native_generation_sha256']
    headpath=HERE/('frozen' if a.split=='confirmation' else 'calibrated')/a.family/'selected.json'
    head=json.loads(headpath.read_text())
    assert hashlib.sha256(Path(head['value_path']).read_bytes()).hexdigest()==head['value_sha256'],'Value weights changed after development selection'
    assert hashlib.sha256(Path(head['late']['value_path']).read_bytes()).hexdigest()==head['late']['value_sha256'],'Late weights changed after selection'
    rows=read(folder/'generation.jsonl')
    balance_rank={r['id']:i for i,r in enumerate(sorted(rows,key=lambda r:hashlib.sha256(('balanced-pair-v2'+r['id']).encode()).hexdigest()))}
    rows=sorted(rows,key=lambda r:hashlib.sha256(('b155-serving-v1'+r['id']).encode()).hexdigest())
    preferred=rows[a.shard_index::a.num_shards];own={r['id'] for r in preferred};rows=preferred+[r for r in rows if r['id'] not in own]
    out=HERE/('calibration_serving' if a.split=='calibration' else 'confirmation')/'timing'/a.family
    rows=[r for r in rows if not (out/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists()]
    if not rows:return
    # Startup integrity work is excluded equally from every timed method.
    # Actual question images must match the originally retrieved bitmap bytes.
    images={p['path']:p['sha256'] for r in rows for p in r['candidate_pages']}
    for path,digest in images.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,('Changed retrieved bitmap',path)
    bm.CHUNKS=folder/'corpus';index=bm.BM25('all')
    pair=EarlyPair(a.family,a.model,list(map(int,a.gpus.split(','))),head['value_path'],head.get('feature_kind','full'),late_path=head['late']['value_path'])
    try:
        for pages in [rows[0]['candidate_pages'],None]:
            for actor in [0,1]:pair.send(actor,'','Reply OK.',pages,1)
            for actor in [0,1]:pair.recv(actor,'excluded_warmup',[])
        for actor in [0,1]:pair.decide_root(actor,rows[0],'Warmup.',head['prefix'],dict(input_tokens=1,output_tokens=1,max_tokens=1))
        for actor in [0,1]:pair.recv(actor,'excluded_policy_warmup',[])
        last_question_seconds=None
        hard_end=float(os.environ.get('SLURM_JOB_END_TIME','inf'))
        for r in rows:
            if last_question_seconds is not None and time.time()+1.35*last_question_seconds+30>=hard_end:break
            question_tick=time.perf_counter()
            if time.time()>=float(os.environ.get('SERVE_DEADLINE_UNIX','inf')):break
            stem=hashlib.sha256(r['id'].encode()).hexdigest()
            if (out/(stem+'.json')).exists():continue
            claim=HERE/'serving_claims'/a.family/stem;claim.parent.mkdir(parents=True,exist_ok=True)
            try:claim.mkdir()
            except FileExistsError:continue
            try:
                modes=['always_reference','adaptive','prefix_only','text_prefix_only','direct_512','text_512','aligned_text_512']
                if head['profile']!='fusion':modes.append('fusion_control')
                random.Random('steady-method-order-v2'+r['id']).shuffle(modes)
                ia,ib=modes.index('always_reference'),modes.index('adaptive')
                if (ia<ib)!=(balance_rank[r['id']]<len(balance_rank)//2):modes[ia],modes[ib]=modes[ib],modes[ia]
                record=dict(id=r['id'],family=a.family,order=modes,source_group_id=r['source_group_id'],
                    references_used_by_generation=False,head_sha256=hashlib.sha256(headpath.read_bytes()).hexdigest(),
                    loading_warmup_excluded_equally=True,gpu_masks=pair.masks,source_chunks_are_from_retrieved_documents_only=True)
                progress=HERE/'timing_progress'/a.family/(stem+'.json')
                if progress.exists():
                    previous=json.loads(progress.read_text())
                    assert previous['head_sha256']==record['head_sha256'],'Changed head during a timing checkpoint'
                    for m in modes:
                        if m in previous:record[m]=previous[m]
                    for key in ['excluded_query_shape_warmup_gpu_seconds','warmup_answer_identity_parity']:
                        record[key]=previous.get(key,{})
                    # Preserve a completed paired measurement, never one half
                    # collected on a different reader replica or node.
                    if ('always_reference' in record)!=('adaptive' in record):
                        record.pop('always_reference',None);record.pop('adaptive',None)
                active_modes=[m for m in modes if m not in record]
                record['collection_resumed_modes']=[m for m in modes if m in record]
                excluded_warmup={}
                # Equal method-specific query-shape warmup prevents the first
                # method from paying kernel selection/compilation for the next.
                # No answers, KV state or classifier updates are reused.
                for phase in ['excluded_shape_warmup','measured']:
                    for mode in active_modes:
                        if mode in ['prefix_only','text_prefix_only','direct_512','text_512','aligned_text_512']:
                            tick=time.perf_counter();trace=[];pair.flag[0]=0
                            is_text=mode in ['text_512','aligned_text_512'];user='Question: '+r['question'];system=TEXT if is_text else DIRECT;cap=512
                            if is_text:
                                if mode=='aligned_text_512':
                                    from systems.b156_native_source_clean_policy.native import retrieve_chunks
                                    chunks=retrieve_chunks(index,r['question'],{p['document_id'] for p in r['candidate_pages']})
                                else:chunks=index.retrieve(r['question'])
                                user+='\n\nRetrieved text chunks:\n'+context(chunks)
                            if mode=='prefix_only':
                                from systems.b104_visdom_reader.run_visdom import reader_prompt,GENERIC_QA_PROMPT
                                if head['prefix']=='visual':system='';user=reader_prompt(r['question'],GENERIC_QA_PROMPT,'visual')
                                else:cap=256
                            if mode=='text_prefix_only':
                                from systems.b104_visdom_reader.run_visdom import reader_prompt,GENERIC_QA_PROMPT
                                system='';user=reader_prompt(r['question'],GENERIC_QA_PROMPT,'text',context(index.retrieve(r['question'])));is_text=True
                            pair.send(0,system,user,None if is_text else r['candidate_pages'],cap)
                            raw=pair.recv(0,mode,trace)[0];elapsed=time.perf_counter()-tick
                            if mode=='text_prefix_only' or (mode=='prefix_only' and head['prefix']=='visual'):
                                from systems.b104_visdom_reader.run_visdom import extract_sections
                                raw=extract_sections(raw)['Answer']
                            record[mode]=dict(answer=raw.strip(),profile=mode,exit_stage='single_reader',response_seconds=elapsed,
                                answer_ready_seconds=elapsed,gpu_seconds=sum(v['generation_gpu_seconds'] for v in trace),
                                calls_started=1,policy_forwards=0,trace=trace,active_gpu_replicas=1)
                        elif mode=='fusion_control':
                            record[mode]=execute(pair,dict(head,profile='fusion',prefix='visual'),r,index,'always_reference')
                        else:record[mode]=execute(pair,head,r,index,mode)
                        if phase=='measured':
                            record[mode]['measurement_provenance']=dict(gpu_masks=pair.masks,job=os.environ.get('SLURM_JOB_ID'),host=__import__('socket').gethostname())
                            record.setdefault('excluded_query_shape_warmup_gpu_seconds',{})[mode]=excluded_warmup[mode]['gpu_seconds']
                            record.setdefault('warmup_answer_identity_parity',{})[mode]=excluded_warmup[mode]['answer']==record[mode]['answer']
                            atomic(progress,record)
                            if time.time()>=float(os.environ.get('SERVE_DEADLINE_UNIX','inf')) and any(m not in record for m in modes):return
                    if phase=='excluded_shape_warmup':excluded_warmup={m:record.pop(m) for m in active_modes}
                record['timing_protocol']='All methods warmed on the same question; independently shuffled timed order with exactly balanced reference/adaptive precedence. Steady-state intervals, not cold-start or allocated billing.'
                record.setdefault('excluded_query_shape_warmup_gpu_seconds',{}).update({m:excluded_warmup[m]['gpu_seconds'] for m in active_modes})
                record.setdefault('warmup_answer_identity_parity',{}).update({m:excluded_warmup[m]['answer']==record[m]['answer'] for m in active_modes})
                if head['profile']=='fusion':record['fusion_control']=dict(record['always_reference'],alias_of='Identical fusion reference')
                if record['adaptive']['exit_stage']=='full':
                    record['rejected_full_answer_bitwise_parity']=record['adaptive']['answer']==record['always_reference']['answer']
                record['completed_candidate_identity_parity']=all(
                    record['always_reference']['candidate_answers'][root]==candidate
                    for root,candidate in record['adaptive']['candidate_answers'].items())
                if a.split=='calibration':
                    matches=[]
                    for root,candidate in record['always_reference']['candidate_answers'].items():
                        bank='prefix_text' if root=='text' else 'prefix'
                        cached=SOURCE/bank/'calibration'/a.family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')
                        old=json.loads(cached.read_text());matches.append(old['draft']==candidate)
                    for root,candidate in record['adaptive']['candidate_answers'].items():
                        matches.append(record['always_reference']['candidate_answers'][root]==candidate)
                    record['prefix_matches_offline_calibration']=all(matches)
                    policy_parity=[];score_deltas=[]
                    bank='calibration_metadata' if head.get('feature_kind')=='metadata' else 'calibration'
                    for root,actual in record['adaptive']['root_scores'].items():
                        if root.startswith('late:'):continue
                        uid=root+'::'+r['id']
                        cached=json.loads((PREVIOUS/bank/a.family/(hashlib.sha256(uid.encode()).hexdigest()+'.json')).read_text())['policy']['logit_margin']
                        threshold=head['nodes'][root]['margin']
                        policy_parity.append((actual>=threshold)==(cached>=threshold));score_deltas.append(abs(actual-cached))
                    record['calibration_policy_action_parity']=all(policy_parity)
                    source_parity=[]
                    for v in record['adaptive']['trace']:
                        if not v['stage'].startswith('policy_') or v['stage'].startswith('policy_late_'):continue
                        root=v['stage'][7:];uid=root+'::'+r['id']
                        f=PREVIOUS/'features/calibration'/a.family/(hashlib.sha256(uid.encode()).hexdigest()+'.json')
                        feature=json.loads(f.read_text());source_parity.append(v.get('feature_kind')=='metadata' or v['policy_input_sha256']==feature['input_sha256'])
                    record['policy_feature_input_parity']=all(source_parity)
                    record['max_calibration_policy_logit_difference']=max(score_deltas,default=0.)
                    late_parity=[]
                    for v in record['adaptive']['trace']:
                        if not v['stage'].startswith('policy_late_'):continue
                        uid=v['root']+'::'+r['id'];cached=json.loads((HERE/'calibration'/a.family/(hashlib.sha256(uid.encode()).hexdigest()+'.json')).read_text())
                        threshold=head['late']['thresholds'][v['root']]
                        late_parity.append(v['feature_sha256']==cached['feature_sha256'] and (v['policy_score']>=threshold)==(cached['score']>=threshold))
                    record['late_policy_action_and_feature_parity']=all(late_parity)
                atomic(out/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json'),record)
                progress.unlink(missing_ok=True)
                print(json.dumps(dict(id=r['id'],family=a.family,split=a.split,exit=record['adaptive']['exit_stage'])),flush=True)
            finally:claim.rmdir()
            last_question_seconds=time.perf_counter()-question_tick
    finally:pair.close()

if __name__=='__main__':main()
