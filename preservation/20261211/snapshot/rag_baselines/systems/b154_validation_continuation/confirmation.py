"""Frozen policy confirmation on untouched native documents, with cheap controls."""
import argparse,hashlib,json,time
from systems.b152_repair_coverage.runtime import ValuePair,execute
from systems.b139_shared_prefix_controller.run import ROOT,bm,atomic,context
from systems.b136_text_only_rag.run import SYSTEM as TEXT
from systems.b154_validation_continuation.prepare import HERE

def main():
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model');p.add_argument('--gpus',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,required=True);a=p.parse_args();freeze=json.loads((HERE/'frozen/FINAL_FREEZE.json').read_text())
 for path,digest in freeze['serving_artifact_sha256'].items():assert hashlib.sha256(__import__('pathlib').Path(path).read_bytes()).hexdigest()==digest,('Changed after freeze',path)
 assert hashlib.sha256((HERE/'native_confirmation/generation.jsonl').read_bytes()).hexdigest()==freeze['native_generation_sha256'];head=json.loads((HERE/'frozen'/a.family/'selected.json').read_text());rows=list(map(json.loads,(HERE/'native_confirmation/generation.jsonl').read_text().splitlines()));assert len(rows)==200;rows=sorted(rows,key=lambda r:hashlib.sha256(('b146-native-serving-v1'+r['id']).encode()).hexdigest());rows=rows[a.shard_index::a.num_shards];dest=HERE/'confirmation/timing'/a.family;rows=[r for r in rows if not (dest/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists()]
 if not rows:return
 bm.CHUNKS=HERE/'native_confirmation/corpus';index=bm.BM25('all');pair=ValuePair(a.family,a.model,list(map(int,a.gpus.split(','))),head['adapter_path']);early={'profile':head['profile'],'prefix':head['prefix']};join={'enabled':head['enabled'],'margin':head['margin']}
 try:
  for pages in [rows[0]['candidate_pages'],None]:
   for actor in [0,1]:pair.send(actor,'','Reply OK.',pages,1)
   for actor in [0,1]:pair.recv(actor,'excluded_warmup',[])
  pair.decide(0,'Is this a warmup?','OK','','');pair.recv(0,'excluded_policy_warmup',[])
  for r in rows:
   modes=['always_reference','adaptive','direct_512','text_512']
   if head['profile']!='fusion':modes.append('fusion_control')
   shift=int(hashlib.sha256(r['id'].encode()).hexdigest()[:8],16)%len(modes);modes=modes[shift:]+modes[:shift];v={'id':r['id'],'family':a.family,'order':modes,'policy_and_reader_loading_and_warmup_excluded_equally':True,'gpu_masks':pair.masks,'references_used_by_generation':False,'freeze_sha256':hashlib.sha256((HERE/'frozen/FINAL_FREEZE.json').read_bytes()).hexdigest()}
   for mode in modes:
    if mode=='text_512':
     tick=time.perf_counter();trace=[];pair.send(0,TEXT,'Question: '+r['question']+'\n\nRetrieved text chunks:\n'+context(index.retrieve(r['question'])),cap=512);text=pair.recv(0,'text_512',trace)[0];elapsed=time.perf_counter()-tick;v[mode]={'answer':text.strip(),'profile':'text_512','exit_stage':'single_reader','response_seconds':elapsed,'answer_ready_seconds':elapsed,'gpu_seconds':sum(x['generation_gpu_seconds'] for x in trace),'calls_started':1,'policy_forwards':0,'gate_seconds':0.,'trace':trace,'active_gpu_replicas':1}
    elif mode=='fusion_control':v[mode]=execute(pair,{'profile':'fusion','prefix':'visual'},{'enabled':False},r,index,'always_reference')
    else:v[mode]=execute(pair,early,join,r,index,mode)
   if head['profile']=='fusion':v['fusion_control']={**v['always_reference'],'alias_of':'Identical reference VisDoM pipeline and native measurement'}
   atomic(dest/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json'),v);print(json.dumps({'id':r['id'],'family':a.family,'done':True}),flush=True)
 finally:pair.close()
if __name__=='__main__':main()
