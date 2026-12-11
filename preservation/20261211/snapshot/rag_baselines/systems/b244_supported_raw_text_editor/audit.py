import argparse,json,time
from systems.b241_raw_text_availability import run as shared
from systems.b244_supported_raw_text_editor.data import HERE,ROOT,prepare,build
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b159_native_refinement_value.workflow import submit
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['workflow','judge']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=2);a=p.parse_args()
 if a.phase=='judge':
  shared.HERE=HERE;shared.judge(a)
 else:
  prepare();j=None
  while j is None:
   j=submit(str(HERE/'frontier/grade.sbatch'),[0,1])
   if j is None:time.sleep(20)
  atomic(HERE/'JOB.json',dict(job=j))
  while not all((HERE/'labels'/(r['uid']+'.json')).exists() for r in read(HERE/'INPUTS.jsonl')):time.sleep(20)
  build()
