"""Newly trained checkers on a second small benchmark panel, with stage reuse."""
import argparse,os,time,fcntl
from systems.b345_candidate_checker_retraining.common import *

def main(args):
 import systems.b344_check_refine_candidate_pilot.run as replay
 from systems.b345_candidate_checker_retraining.critic import make_pair,source_state
 key=args.family;f=base_family(key);v=variant(key);folder=HERE/'variant_runs'/v
 replay.HERE=folder;replay.VARIANTS={v:dict(initial=spec(key)['initial'],refine=spec(key)['refine'])}
 rows=read(HERE/'INPUTS.jsonl');rows=rows[:4][args.worker::4] if args.smoke else rows[args.batch*4+args.worker::16]
 missing=[r for r in rows if not (folder/'full'/f/stem(r)).exists()]
 if not missing:return
 pair=make_pair(key,args.endpoint);pair.pilot_corpora={};pair.cache_salt='345:setup';pair.pilot_checker_retrained=True;pair.pilot_checker_view=spec(key)['view'];pair.pilot_config_path=config_path(key)
 def prefix(row):
  start=time.perf_counter();state=source_state(pair.root,pair.adapted,row,key)
  return state,dict(wall_seconds=time.perf_counter()-start,generated_tokens=1,view=spec(key)['view'])
 pair.pilot_prefill=prefix
 try:
  for row in missing:
   if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-180:break
   with (folder/'locks'/f/(stem(row)+'.lock')).open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    if not (folder/'full'/f/stem(row)).exists():replay.process(row,f,pair)
 finally:pair.pool.shutdown();pair.cache_pool.shutdown()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--batch',type=int,default=0);p.add_argument('--worker',type=int,default=0);p.add_argument('--endpoint',required=True);p.add_argument('--smoke',action='store_true');main(p.parse_args())
