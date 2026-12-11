"""Matched warmed 32-case/family fresh cost panel; no quality labels."""
import argparse,hashlib,json,os,socket,time
from systems.b244_supported_raw_text_editor.collect import ROOT,HERE,SOURCE
from systems.b244_supported_raw_text_editor.runtime import Pair,execute
from systems.b139_shared_prefix_controller.run import bm
from systems.b156_native_source_clean_policy.native import read,atomic

REPL=ROOT/'experiments/b247_fixed_latency_replication'
def main():
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--gpus',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=64);a=p.parse_args();cfg=json.loads((HERE/'FROZEN.json').read_text())['families'][a.family];selected=json.loads((REPL/'COHORT.json').read_text());by={r['id']:r for r in read(SOURCE/'splits/confirmation/generation.jsonl')};rows=[by[q] for q in selected];ranks={r['id']:i for i,r in enumerate(rows)};rows=rows[a.shard_index::a.num_shards];bm.CHUNKS=SOURCE/'splits/confirmation/corpus';index=bm.BM25('all');pair=Pair(a.family,a.model,list(map(int,a.gpus.split(','))),cfg)
 try:
  for i in [0,1]:pair.send(i,'','Reply OK.',cap=1)
  for i in [0,1]:pair.recv(i,'warmup',[])
  for row in rows:
   if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-110:return
   name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=REPL/'records'/a.family/name
   if dest.exists():continue
   order=['reference','controller'] if ranks[row['id']]%2==0 else ['controller','reference'];values={};warm={}
   for phase in ['warmup','measured']:
    for mode in order:
     v=execute(pair,row,index,mode);v['measurement_provenance']=dict(job=os.environ.get('SLURM_JOB_ID'),host=socket.gethostname(),gpu_masks=pair.masks);(warm if phase=='warmup' else values)[mode]=v
   ctrl=json.loads((ROOT/'experiments/b235_sealed_fresh_controls/sealed_controls'/a.family/name).read_text());checks=dict(warmup_parity=all(warm[m]['answer']==values[m]['answer'] for m in order),reference_cached_parity=values['reference']['answer']==ctrl['reference_answer'],same_joint=values['reference']['joint_answer']==values['controller']['joint_answer']==ctrl['joint_answer'],caps_at_most512=all(t['max_tokens']<=512 for v in values.values() for t in v['trace']));candidate=HERE/'fresh'/a.family/name
   if candidate.exists():checks['frozen_cached_parity']=values['controller']['answer']==json.loads(candidate.read_text())['answer']
   atomic(dest,dict(id=row['id'],family=a.family,source_group_id=row['source_group_id'],modes=values,order=order,checks=checks,quality_labels_not_loaded=True));assert all(checks.values()),checks;print(json.dumps(dict(id=row['id'],family=a.family,checks=checks)),flush=True)
 finally:pair.close()
if __name__=='__main__':main()
