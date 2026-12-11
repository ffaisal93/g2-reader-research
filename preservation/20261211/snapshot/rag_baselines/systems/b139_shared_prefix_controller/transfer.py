"""Untouched original-question transfer with the already frozen controller."""
import argparse,hashlib,json,time
import joblib
from systems.b139_shared_prefix_controller.run import EXP,Reader,bm,atomic,DIRECT
from systems.b139_shared_prefix_controller.benchmark import execute
def main():
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model');p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=32);p.add_argument('--head-root');p.add_argument('--output');p.add_argument('--skip-direct-control',action='store_true');a=p.parse_args()
 from pathlib import Path
 base=EXP/'natural_transfer';output=Path(a.output) if a.output else base;heads=Path(a.head_root) if a.head_root else EXP;assert (base/'CORPUS.json').exists();head=joblib.load(heads/'frozen'/a.family/'head.joblib');reader=Reader(a.family,a.model);bm.CHUNKS=base/'corpus';index=bm.BM25('all')
 rows=sorted(map(json.loads,(base/'generation.jsonl').read_text().splitlines()),key=lambda r:hashlib.sha256(('natural-timing-v1'+r['id']).encode()).hexdigest())
 for n,r in enumerate(rows):
  if n%a.num_shards!=a.shard_index:continue
  stem=hashlib.sha256(r['id'].encode()).hexdigest();dest=output/'timing'/a.family/(stem+'.json');partial=output/'checkpoints'/a.family/(stem+'.json')
  if dest.exists():continue
  modes=['always_reference','cascade'] if a.skip_direct_control else ['always_reference','cascade','direct_512'];modes=modes[n%len(modes):]+modes[:n%len(modes)]
  v=json.loads(partial.read_text()) if partial.exists() else {'id':r['id'],'family':a.family,'order':modes,'references_used_by_generation':False,'frozen_before_transfer':True}
  for mode in modes:
   if mode in v:continue
   if mode=='direct_512':
    start=time.perf_counter();value,_,_=reader.generate(DIRECT,'Question: '+r['question'],r['candidate_pages'],512);v[mode]={'answer':value['answer'],'wall_seconds':time.perf_counter()-start,'gpu_seconds':value['generation_gpu_seconds'],'calls':1,'input_tokens':value['input_tokens'],'output_tokens':value['output_tokens'],'trace':[{'stage':'direct_512',**value}]}
   else:v[mode]=execute(reader,head,r,index,mode,head['reference_profile'] if mode=='always_reference' else head['profile'])
   atomic(partial,v)
  atomic(dest,v);print(json.dumps({'id':r['id'],'done':True}),flush=True)
if __name__=='__main__':main()
