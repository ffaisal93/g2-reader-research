"""Matched native measurement; confirmation requires a complete frozen protocol."""
import argparse,hashlib,json,time
from pathlib import Path
from systems.b156_native_source_clean_policy.reserve import ROOT,HERE
from systems.b156_native_source_clean_policy.native import read
from systems.b156_native_source_clean_policy.runtime import EarlyPair,execute
from systems.b139_shared_prefix_controller.run import bm,atomic,context,DIRECT
from systems.b136_text_only_rag.run import SYSTEM as TEXT

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model');p.add_argument('--gpus',required=True)
    p.add_argument('--split',required=True,choices=['calibration','confirmation']);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,required=True)
    a=p.parse_args();folder=HERE/'splits'/a.split
    if a.split=='confirmation':
        frozen=json.loads((HERE/'frozen/FINAL_FREEZE.json').read_text())
        for path,digest in frozen['serving_artifact_sha256'].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,('Changed after freeze',path)
        for path,digest in frozen['native_data_sha256'].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,('Native data changed after freeze',path)
        assert hashlib.sha256((folder/'generation.jsonl').read_bytes()).hexdigest()==frozen['native_generation_sha256']
    headpath=HERE/('frozen' if a.split=='confirmation' else 'calibrated')/a.family/'selected.json'
    head=json.loads(headpath.read_text());rows=read(folder/'generation.jsonl')
    rows=sorted(rows,key=lambda r:hashlib.sha256(('b155-serving-v1'+r['id']).encode()).hexdigest())[a.shard_index::a.num_shards]
    out=HERE/('calibration_serving' if a.split=='calibration' else 'confirmation')/'timing'/a.family
    rows=[r for r in rows if not (out/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists()]
    if not rows:return
    # Startup integrity work is excluded equally from every timed method.
    # Actual question images must match the originally retrieved bitmap bytes.
    images={p['path']:p['sha256'] for r in rows for p in r['candidate_pages']}
    for path,digest in images.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,('Changed retrieved bitmap',path)
    bm.CHUNKS=folder/'corpus';index=bm.BM25('all')
    pair=EarlyPair(a.family,a.model,list(map(int,a.gpus.split(','))),head['adapter_path'])
    try:
        for pages in [rows[0]['candidate_pages'],None]:
            for actor in [0,1]:pair.send(actor,'','Reply OK.',pages,1)
            for actor in [0,1]:pair.recv(actor,'excluded_warmup',[])
        for actor in [0,1]:pair.decide(actor,rows[0],'Warmup.')
        for actor in [0,1]:pair.recv(actor,'excluded_policy_warmup',[])
        for r in rows:
            modes=['always_reference','adaptive','prefix_only','text_prefix_only','direct_512','text_512','aligned_text_512']
            if head['profile']!='fusion':modes.append('fusion_control')
            shift=int(hashlib.sha256(r['id'].encode()).hexdigest()[:8],16)%len(modes);modes=modes[shift:]+modes[:shift]
            record=dict(id=r['id'],family=a.family,order=modes,source_group_id=r['source_group_id'],
                references_used_by_generation=False,head_sha256=hashlib.sha256(headpath.read_bytes()).hexdigest(),
                loading_warmup_excluded_equally=True,gpu_masks=pair.masks,source_chunks_are_from_retrieved_documents_only=True)
            for mode in modes:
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
                    cached=HERE/bank/'calibration'/a.family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')
                    old=json.loads(cached.read_text());matches.append(old['draft']==candidate)
                for root,candidate in record['adaptive']['candidate_answers'].items():
                    matches.append(record['always_reference']['candidate_answers'][root]==candidate)
                record['prefix_matches_offline_calibration']=all(matches)
                policy_parity=[];score_deltas=[]
                bank='calibration_base' if head['kind']=='base' else 'calibration'
                for root,actual in record['adaptive']['root_scores'].items():
                    uid=root+'::'+r['id']
                    cached=json.loads((HERE/bank/a.family/(hashlib.sha256(uid.encode()).hexdigest()+'.json')).read_text())['policy']['logit_margin']
                    threshold=head['nodes'][root]['margin']
                    policy_parity.append((actual>=threshold)==(cached>=threshold));score_deltas.append(abs(actual-cached))
                record['calibration_policy_action_parity']=all(policy_parity)
                record['max_calibration_policy_logit_difference']=max(score_deltas,default=0.)
            atomic(out/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json'),record)
            print(json.dumps(dict(id=r['id'],family=a.family,split=a.split,exit=record['adaptive']['exit_stage'])),flush=True)
    finally:pair.close()

if __name__=='__main__':main()
