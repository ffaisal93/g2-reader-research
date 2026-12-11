"""Fixed 32-case per family counterbalanced actual two-replica cost panel."""
import argparse,hashlib,json,os,socket
from systems.b250_exact_parallel_graph.collect import ROOT,HERE,SOURCE,checks
from systems.b250_exact_parallel_graph.runtime import Pair
from systems.b194_joint_reuse_value.runtime import execute
from systems.b139_shared_prefix_controller.run import bm
from systems.b156_native_source_clean_policy.native import read,atomic

def main():
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--gpus',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=16);a=p.parse_args()
 rows=sorted(read(SOURCE/'splits/confirmation/generation.jsonl'),key=lambda r:hashlib.sha256(('parallel-graph250'+r['id']).encode()).hexdigest())[:32];ranks={r['id']:i for i,r in enumerate(rows)};bm.CHUNKS=SOURCE/'splits/confirmation/corpus';index=bm.BM25('all');pair=Pair(a.family,a.model,list(map(int,a.gpus.split(','))))
 try:
  for row in rows[a.shard_index::a.num_shards]:
   name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'cost'/a.family/name
   if dest.exists():continue
   order=['reference','adaptive'] if ranks[row['id']]%2==0 else ['adaptive','reference'];values={};warm={}
   for phase in ['warmup','measured']:
    for mode in order:
     pair.mode(mode=='adaptive');v=execute(pair,row,index,'always_full');v['measurement_provenance']=dict(job=os.environ.get('SLURM_JOB_ID'),host=socket.gethostname(),gpu_masks=pair.masks);(warm if phase=='warmup' else values)[mode]=v
   old=json.loads((ROOT/'experiments/b235_sealed_fresh_controls/sealed_controls'/a.family/name).read_text());validation={}
   for mode,v in values.items():
    stages={('joint' if x['stage']=='joint' else x['stage'].removeprefix('reuse_')):x for x in v['trace']}
    validation.update({mode+':'+k:b for k,b in checks(stages,old).items()});validation[mode+':warm_parity']={x['stage']:x['answer'] for x in warm[mode]['trace']}=={x['stage']:x['answer'] for x in v['trace']};validation[mode+':five_calls']=len(v['trace'])==5
   atomic(dest,dict(id=row['id'],family=a.family,source_group_id=row['source_group_id'],modes=values,warmup=warm,order=order,checks=validation));assert all(validation.values()),validation
   print(json.dumps(dict(id=row['id'],checks=validation)),flush=True)
 finally:pair.close()
if __name__=='__main__':main()
