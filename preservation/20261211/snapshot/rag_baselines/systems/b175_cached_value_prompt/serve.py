"""Matched development execution of the cheap-first cascade and controls."""
import argparse,hashlib,json,os,random,socket,time
from pathlib import Path
from systems.b175_cached_value_prompt.train import HERE,SOURCE,CHEAP
from systems.b175_cached_value_prompt.runtime import Pair,execute
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b139_shared_prefix_controller.run import bm,DIRECT,context
from systems.b136_text_only_rag.run import SYSTEM as DIRECT_TEXT

MODES=['always_reference','adaptive','cheap_only','nonempty_gate','direct_512','direct_text_512']

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True)
    p.add_argument('--split',choices=['calibration'],default='calibration')
    p.add_argument('--gpus',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,required=True);a=p.parse_args()
    headpath=HERE/'calibrated'/a.family/'selected.json';head=json.loads(headpath.read_text())
    rows=read(SOURCE/'splits/calibration/generation.jsonl');assert len(rows)==128
    rank={r['id']:i for i,r in enumerate(sorted(rows,key=lambda r:hashlib.sha256(('cached-policy-pair175'+r['id']).encode()).hexdigest()))}
    rows=sorted(rows,key=lambda r:hashlib.sha256(('cached-policy-serving175'+r['id']).encode()).hexdigest())
    preferred=rows[a.shard_index::a.num_shards];own={r['id'] for r in preferred};rows=preferred+[r for r in rows if r['id'] not in own]
    out=HERE/'calibration_serving/timing'/a.family
    rows=[r for r in rows if not (out/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists()]
    if not rows:return
    for path,digest in {p['path']:p['sha256'] for r in rows for p in r['candidate_pages']}.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,('Changed retrieved bitmap',path)
    bm.CHUNKS=SOURCE/'splits/calibration/corpus';index=bm.BM25('all')
    pair=Pair(a.family,a.model,list(map(int,a.gpus.split(','))),head)
    try:
        for actor in [0,1]:pair.send(actor,'','Reply OK.',cap=1)
        for actor in [0,1]:pair.recv(actor,'excluded_warmup',[])
        for r in rows:
            if time.time()>=float(os.environ.get('SERVE_DEADLINE_UNIX','inf')):break
            stem=hashlib.sha256(r['id'].encode()).hexdigest();dest=out/(stem+'.json')
            if dest.exists():continue
            claim=HERE/'serving_claims'/a.family/stem;claim.parent.mkdir(parents=True,exist_ok=True)
            try:claim.mkdir()
            except FileExistsError:continue
            try:
                assert index.retrieve(r['question'])==r['original_chunks'],'Cheap stage retrieval differs from its training input'
                modes=list(MODES);random.Random('cached-policy-order175'+r['id']).shuffle(modes)
                ia,ib=modes.index('always_reference'),modes.index('adaptive')
                if (ia<ib)!=(rank[r['id']]<64):modes[ia],modes[ib]=modes[ib],modes[ia]
                record=dict(id=r['id'],family=a.family,source_group_id=r['source_group_id'],order=modes,
                    head_sha256=hashlib.sha256(headpath.read_bytes()).hexdigest(),references_used_by_generation=False,
                    gpu_masks=pair.masks,loading_warmup_excluded_equally=True)
                progress=HERE/'timing_progress'/a.family/(stem+'.json')
                if progress.exists():
                    old=json.loads(progress.read_text());assert old['head_sha256']==record['head_sha256']
                    for mode in modes:
                        if mode in old:record[mode]=old[mode]
                    for k in ['excluded_query_shape_warmup_gpu_seconds','warmup_answer_identity_parity']:record[k]=old.get(k,{})
                    if ('always_reference' in record)!=('adaptive' in record):
                        record.pop('always_reference',None);record.pop('adaptive',None)
                active=[m for m in modes if m not in record];warmup={}
                for phase in ['excluded_shape_warmup','measured']:
                    for mode in active:
                        if mode in ['direct_512','direct_text_512']:
                            tick=time.perf_counter();trace=[];pair.send(0,DIRECT,'Question: '+r['question'],r['candidate_pages'],512) if mode=='direct_512' else pair.send(0,DIRECT_TEXT,'Question: '+r['question']+'\n\nRetrieved text chunks:\n'+context(r['original_chunks']),cap=512)
                            raw=pair.recv(0,mode,trace)[0];value=dict(answer=raw.strip(),gpu_seconds=sum(v['generation_gpu_seconds'] for v in trace),
                                response_seconds=time.perf_counter()-tick,trace=trace,calls_started=1,exit_stage='single_visual_reader' if mode=='direct_512' else 'single_text_reader')
                        else:value=execute(pair,head,r,index,mode)
                        if phase=='excluded_shape_warmup':warmup[mode]=value
                        else:
                            value['measurement_provenance']=dict(job=os.environ.get('SLURM_JOB_ID'),host=socket.gethostname(),gpu_masks=pair.masks)
                            record[mode]=value;record.setdefault('excluded_query_shape_warmup_gpu_seconds',{})[mode]=warmup[mode]['gpu_seconds']
                            record.setdefault('warmup_answer_identity_parity',{})[mode]=warmup[mode]['answer']==value['answer']
                            atomic(progress,record)
                            if time.time()>=float(os.environ.get('SERVE_DEADLINE_UNIX','inf')) and any(m not in record for m in modes):return
                cheap=json.loads((CHEAP/'candidates/calibration'/a.family/(stem+'.json')).read_text())
                gate=json.loads((HERE/'calibration'/a.family/(stem+'.json')).read_text())
                actual=record['adaptive'];accepted=actual['exit_stage']=='cheap_text'
                record['calibration_policy_action_parity']=accepted==gate['accepted']
                record['cheap_input_and_answer_parity']=all(record[m]['cheap_answer']==cheap['answer'] and record[m]['cheap_input_sha256']==cheap['input_sha256'] for m in ['adaptive','cheap_only','nonempty_gate'])
                record['rejected_full_answer_bitwise_parity']=accepted or actual['answer']==record['always_reference']['answer']
                record['accepted_has_no_visual_work']=not accepted or not actual['visual_reader_started']
                record['timing_protocol']='All methods warmed on the same question; independently shuffled timed order with exactly balanced reference/adaptive precedence. Steady-state intervals, not cold-start or allocated billing.'
                assert record['calibration_policy_action_parity'] and record['cheap_input_and_answer_parity'] and record['rejected_full_answer_bitwise_parity'] and record['accepted_has_no_visual_work'],record['id']
                assert all(record['warmup_answer_identity_parity'].values()),('Warmup changes answers',record['id'])
                atomic(dest,record);progress.unlink(missing_ok=True)
                print(json.dumps(dict(family=a.family,id=r['id'],accepted=accepted)),flush=True)
            finally:claim.rmdir()
    finally:pair.close()

if __name__=='__main__':main()
