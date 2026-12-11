"""Unchanged native development continuations, with no confirmation access."""
import argparse,hashlib,json,os,socket,time
from pathlib import Path
from systems.b156_native_source_clean_policy.reserve import HERE as SOURCE,ROOT
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b156_native_source_clean_policy.runtime import EarlyPair,execute
from systems.b139_shared_prefix_controller.run import bm

HERE=ROOT/'experiments/b158_native_continuation_value'

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True,choices=['q3','q35','gemma4_e4b']);p.add_argument('--model',required=True);p.add_argument('--gpus',required=True)
    p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,required=True);a=p.parse_args()
    folder=SOURCE/'splits/calibration';rows=read(folder/'generation.jsonl');assert len(rows)==128 and all(r['cascade_split']=='calibration' for r in rows)
    rows.sort(key=lambda r:hashlib.sha256(('b155-serving-v1'+r['id']).encode()).hexdigest())
    preferred=rows[a.shard_index::a.num_shards];own={r['id'] for r in preferred};rows=preferred+[r for r in rows if r['id'] not in own]
    out=HERE/'reference'/a.family;deadline=float(os.environ.get('COLLECT_DEADLINE_UNIX','inf'))
    rows=[r for r in rows if not (out/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists()]
    if not rows or time.time()>=deadline:return
    images={v['path']:v['sha256'] for r in rows for v in r['candidate_pages']}
    for name,digest in images.items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
    bm.CHUNKS=folder/'corpus';index=bm.BM25('all')
    head=dict(profile='full' if a.family=='q35' else 'fusion',prefix='direct' if a.family=='q35' else 'visual',nodes={})
    pair=EarlyPair(a.family,a.model,list(map(int,a.gpus.split(','))),None)
    try:
        for pages in [rows[0]['candidate_pages'],None]:
            for actor in [0,1]:pair.send(actor,'','Reply OK.',pages,1)
            for actor in [0,1]:pair.recv(actor,'excluded_reference_warmup',[])
        for r in rows:
            if time.time()>=deadline:break
            stem=hashlib.sha256(r['id'].encode()).hexdigest();dest=out/(stem+'.json');claim=HERE/'claims'/a.family/stem
            if dest.exists():continue
            claim.parent.mkdir(parents=True,exist_ok=True)
            try:claim.mkdir()
            except FileExistsError:continue
            try:
                atomic(claim/'owner.json',dict(job=os.environ.get('SLURM_JOB_ID'),host=socket.gethostname(),pid=os.getpid(),id=r['id']))
                if dest.exists():continue
                value=execute(pair,head,r,index,'always_reference');checks={};expected={}
                for root,candidate in value['candidate_answers'].items():
                    bank='prefix_text' if root=='text' else 'prefix';old=json.loads((SOURCE/bank/'calibration'/a.family/(stem+'.json')).read_text())
                    checks[root]=old['draft']==candidate
                    expected[root]=dict(draft=old['draft'],raw_prefix=old['raw_prefix'],generation=old['generation'])
                if not all(checks.values()):
                    atomic(HERE/'parity_mismatches'/a.family/(stem+'_'+str(os.environ.get('SLURM_JOB_ID'))+'_'+str(os.getpid())+'.json'),
                        dict(id=r['id'],question=r['question'],candidate_pages=r['candidate_pages'],expected=expected,actual=value,checks=checks,
                             runtime_source_sha256=hashlib.sha256((ROOT/'systems/b156_native_source_clean_policy/runtime.py').read_bytes()).hexdigest(),
                             diagnostic_only_no_performance_claim=True))
                assert all(checks.values()),('Reference root changed from native calibration cache',a.family,r['id'],checks)
                atomic(dest,dict(id=r['id'],family=a.family,source_group_id=r['source_group_id'],reference=value,
                    cached_root_bitwise_parity=checks,reader_base_weights_unchanged=True,reference_answers_used_by_generation=False,
                    source_generation_sha256=hashlib.sha256((folder/'generation.jsonl').read_bytes()).hexdigest(),
                    development_only=True,confirmation_used=False,loading_and_warmup_excluded=True))
                print(json.dumps(dict(family=a.family,id=r['id'],completed=True,gpu_seconds=value['gpu_seconds'])),flush=True)
            finally:
                (claim/'owner.json').unlink(missing_ok=True);claim.rmdir()
    finally:pair.close()

if __name__=='__main__':main()
