"""Matched512-token budget; fixed head, same inputs, no reference labels online."""
import argparse,hashlib,json,os,socket,time
from pathlib import Path
from systems.b190_budget512_confirmation.data import HERE,ROOT,SOURCE
from systems.b190_budget512_confirmation.runtime import Pair,execute,bm
from systems.b156_native_source_clean_policy.native import read,atomic

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',default='q3');p.add_argument('--model',required=True);p.add_argument('--gpus',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=48);p.add_argument('--pending-ids');a=p.parse_args();assert a.family=='q3'
    frozen=json.loads((HERE/'frozen/FINAL_FREEZE.json').read_text());hp=HERE/'calibrated/q3/selected.json';head=json.loads(hp.read_text());digest=hashlib.sha256(hp.read_bytes()).hexdigest();assert digest==frozen['head_sha256']
    for path,sha in frozen['code_sha256'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha
    rows=read(SOURCE/'splits/confirmation/generation.jsonl');assert len(rows)==200
    rank={r['id']:i for i,r in enumerate(sorted(rows,key=lambda r:hashlib.sha256(('budget512order'+r['id']).encode()).hexdigest()))}
    pending=set(json.loads(Path(a.pending_ids).read_text())) if a.pending_ids else None
    rows=sorted([r for r in rows if pending is None or r['id'] in pending],key=lambda r:hashlib.sha256(('budget512shard'+r['id']).encode()).hexdigest())[a.shard_index::a.num_shards]
    bm.CHUNKS=SOURCE/'splits/confirmation/corpus';index=bm.BM25('all');pair=Pair('q3',a.model,list(map(int,a.gpus.split(','))),hp)
    try:
        for actor in [0,1]:pair.send(actor,'','Reply OK.',cap=1)
        for actor in [0,1]:pair.recv(actor,'excluded_warmup',[])
        for row in rows:
            stem=hashlib.sha256(row['id'].encode()).hexdigest();dest=HERE/'confirmation_serving/q3'/(stem+'.json')
            if dest.exists():continue
            if time.time()>=float(os.environ.get('SLURM_JOB_END_TIME','inf'))-90:return
            assert index.retrieve(row['question'])==row['original_chunks']
            old=json.loads((ROOT/'experiments/b178_solver_prefill_value/confirmation_serving/q3'/(stem+'.json')).read_text())
            modes=['always_reference','adaptive'] if rank[row['id']]<100 else ['adaptive','always_reference'];values={};warm={}
            # A primary pair is never assembled across different replicas.
            for phase in ['warmup','measured']:
                for mode in modes:
                    v=execute(pair,head,row,index,mode);v['measurement_provenance']=dict(job=os.environ.get('SLURM_JOB_ID'),host=socket.gethostname(),gpu_masks=pair.masks)
                    (warm if phase=='warmup' else values)[mode]=v
            accepted=values['adaptive']['exit_stage']=='late_solver_prefill'
            upstream=lambda v:{r['stage']:r['answer'] for r in v['trace'] if r['stage'] in ['visual','text']}
            checks=dict(legacy_upstream_answer_parity=all(upstream(v)==upstream(old['modes']['always_reference']) for v in values.values()),
                frozen_action_parity=accepted==old['accepted'],warmup_answer_parity=all(warm[k]['answer']==v['answer'] for k,v in values.items()),
                rejected_answer_parity=accepted or values['adaptive']['answer']==values['always_reference']['answer'],
                same_replica=values['adaptive']['measurement_provenance']==values['always_reference']['measurement_provenance'],
                all_role_output_caps_at_most512=all(v['max_tokens']<=512 for m in values.values() for v in m['trace']))
            atomic(dest,dict(id=row['id'],family='q3',source_group_id=row['source_group_id'],modes=values,accepted=accepted,checks=checks,order=modes,head_sha256=digest,
                all_max_new_tokens=512,head_weights_and_threshold_unchanged=True,excluded_warmup_gpu_seconds={k:v['gpu_seconds'] for k,v in warm.items()},confirmation_used=True))
            assert all(checks.values()),checks
            print(json.dumps(dict(id=row['id'],completed=True,checks=checks)),flush=True)
    finally:pair.close()
if __name__=='__main__':main()
