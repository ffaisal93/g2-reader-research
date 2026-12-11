"""Three-way matched measurement, with shape warmups and explicit cheap control."""
import argparse,hashlib,json,os,random,socket,time
from pathlib import Path
from systems.b201_decision_value.train import HERE,ROOT
from systems.b191_joint_first_value.collect import SOURCE as DEVELOPMENT_SOURCE
SOURCE=ROOT/'experiments/b197_fresh_native_reserve'
from systems.b201_decision_value.runtime import Pair,execute
from systems.b201_decision_value.train import predict
from systems.b191_joint_first_value.train import loadx
from systems.b139_shared_prefix_controller.run import bm
from systems.b156_native_source_clean_policy.native import read,atomic

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--gpus',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=32);p.add_argument('--smoke',action='store_true');p.add_argument('--split',choices=['calibration','confirmation'],default='confirmation');a=p.parse_args()
    hp=HERE/'calibrated'/a.family/'selected.json';cfg=json.loads(hp.read_text());digest=hashlib.sha256(hp.read_bytes()).hexdigest();source=DEVELOPMENT_SOURCE if a.split=='calibration' else SOURCE;rows=read(source/'splits'/a.split/'generation.jsonl');rank={r['id']:i for i,r in enumerate(sorted(rows,key=lambda r:hashlib.sha256(('joint-first-order191'+r['id']).encode()).hexdigest()))}
    if not a.smoke:
        frozen=json.loads((HERE/'frozen/FINAL_FREEZE.json').read_text());assert digest==frozen['head_sha256'][a.family]
        for path,sha in frozen['code_sha256'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha,path
    if a.smoke:
        assert a.split=='calibration';groups={True:[],False:[]}
        for r in rows:
            name=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';g=json.loads((HERE/'calibration'/a.family/name).read_text());groups[g['continue_full']].append(r)
        selected=[]
        for go in [True,False]:selected.extend(sorted(groups[go],key=lambda r:hashlib.sha256(('smoke191'+r['id']).encode()).hexdigest())[:2])
        used={r['id'] for r in selected}
        for r in sorted(rows,key=lambda r:hashlib.sha256(('smoke191'+r['id']).encode()).hexdigest()):
            if len(selected)==4:break
            if r['id'] not in used:selected.append(r);used.add(r['id'])
        assert len(selected)==4;rows=selected[a.shard_index::2]
    else:rows=sorted(rows,key=lambda r:hashlib.sha256(('joint-first-shard191'+r['id']).encode()).hexdigest())[a.shard_index::a.num_shards]
    folder=HERE/('integrated_smoke' if a.smoke else a.split+'_serving')/a.family;bm.CHUNKS=source/'splits'/a.split/'corpus';index=bm.BM25('all');pair=Pair(a.family,a.model,list(map(int,a.gpus.split(','))),cfg)
    try:
        for actor in [0,1]:pair.send(actor,'','Reply OK.',cap=1)
        for actor in [0,1]:pair.recv(actor,'excluded_warmup',[])
        for r in rows:
            name=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';dest=folder/name
            if dest.exists():continue
            if time.time()>=float(os.environ.get('SLURM_JOB_END_TIME','inf'))-90:return
            modes=['always_full','always_joint','adaptive'];random.Random('joint-first-permutation191'+r['id']).shuffle(modes)
            if (modes.index('always_full')<modes.index('adaptive'))!=(rank[r['id']]<len(rank)//2):
                i,j=modes.index('always_full'),modes.index('adaptive');modes[i],modes[j]=modes[j],modes[i]
            values={};warm={}
            for phase in ['warmup','measured']:
                for mode in modes:
                    v=execute(pair,r,index,mode);v['measurement_provenance']=dict(job=os.environ.get('SLURM_JOB_ID'),host=socket.gethostname(),gpu_masks=pair.masks);(warm if phase=='warmup' else values)[mode]=v
            adaptive=values['adaptive'];checks=dict(warmup_answer_parity=all(warm[k]['answer']==v['answer'] for k,v in values.items()),
                joint_answer_parity=adaptive['joint_answer']==values['always_joint']['answer'],fallback_answer_parity=not adaptive['continued'] or (adaptive['full_answer'] if adaptive['full_answer'] and adaptive['full_answer'].strip() else adaptive['joint_answer'])==values['always_full']['answer'],
                adaptive_answer_is_exact_candidate=adaptive['answer'] in [values['always_joint']['answer'],values['always_full']['answer']],
                all_caps512=all(v['max_tokens']<=512 for m in values.values() for v in m['trace']),same_replica_all_methods=len({json.dumps(v['measurement_provenance'],sort_keys=True) for v in values.values()})==1)
            if a.split=='calibration':
                bank=ROOT/'experiments'/('b194_joint_reuse_value' if cfg['backend']=='reuse' else 'b191_joint_first_value')
                oldpath=bank/'states/calibration'/a.family/name
                old=json.loads(oldpath.read_text());expected=json.loads((HERE/'calibration'/a.family/name).read_text());x=loadx([oldpath],cfg['kind'])[0]
                checks.update(joint_exact_cached_parity=adaptive['joint_answer']==old['joint_answer'],full_exact_cached_parity=values['always_full']['answer']==(old['reference_answer'] if old['reference_answer'].strip() else old['joint_answer']),
                    actual_feature_parity=adaptive['feature_sha256']==hashlib.sha256(x.tobytes()).hexdigest(),action_parity=adaptive['continued']==expected['continue_full'])
            atomic(dest,dict(id=r['id'],family=a.family,source_group_id=r['source_group_id'],modes=values,order=modes,checks=checks,continued=adaptive['continued'],head_sha256=digest,
                smoke=a.smoke,split=a.split,confirmation_used=a.split=='confirmation',head_and_threshold_frozen=True,excluded_warmup_gpu_seconds={k:v['gpu_seconds'] for k,v in warm.items()},
                scope='Actual warmed GPU-generation intervals and response time, not summed forecasts, billed allocation, energy or continuous-batch throughput. Live text retrieval is charged.'))
            assert all(checks.values()),checks
            print(json.dumps(dict(family=a.family,id=r['id'],continued=adaptive['continued'],checks=checks)),flush=True)
    finally:pair.close()
if __name__=='__main__':main()
