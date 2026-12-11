"""Fresh warm serving; preserve equivalent C&R work executed inside the policy."""
import argparse,fcntl,os,random,socket,time
from systems.b349_updated_refine_suite.common import *
from systems.b349_updated_refine_suite.execution import Executor


def main(args):
 from systems.b349_updated_refine_suite.critic import make_pair
 phase=args.phase
 if phase=='smoke':rows=read(HERE/'SMOKE_INPUTS.jsonl')[args.worker::args.workers]
 else:
  rows=read(HERE/'TIMING_INPUTS.jsonl') if phase=='timing' else benchmark_rows()
  rows=rows[args.batch*args.workers+args.worker::args.batches*args.workers]
 category={'smoke':'smoke','full':'benchmark','timing':'timing'}[phase]
 rows=[r for r in rows if not (HERE/category/args.family/stem(r)).exists()]
 if not rows:return
 freeze=json.loads((HERE/'frozen'/(args.family+'_POLICY_FROZEN.json')).read_text())
 assert freeze['policy_sha256']==sha(policy_path(args.family)) and freeze['source_config_sha256']==sha(config_path(args.family))
 policy=json.loads(policy_path(args.family).read_text());assert policy['actions']==ACTIONS
 pair=make_pair(args.family,args.endpoint);corpora={}
 execution_id=uuid.uuid4().hex[:12]
 salt='349:'+execution_id+':'+phase+':'+str(os.environ.get('SLURM_ARRAY_JOB_ID'))+':'+str(os.environ.get('SLURM_ARRAY_TASK_ID'))+':'+str(args.worker)
 try:
  if phase=='smoke' and args.worker==0:
   from systems.b349_updated_refine_suite.technical import validate
   validate(pair,args.family)
  warm=Executor(pair,rows[0],salt+':warm',corpora)
  try:
   for action in range(6):warm.route(action)
   warm_path=HERE/'warm'/(phase+'_'+args.family+'_'+str(args.batch)+'_'+str(args.worker)+'_'+execution_id+'.json')
   atomic(warm_path,dict(id=rows[0]['id'],actions=list(range(6)),trace=warm.trace,discarded_from_measurement=True,cache_salt=salt+':warm',job=os.environ.get('SLURM_JOB_ID')))
  finally:warm.close()
  if phase=='full':
   primary_ids={r['id'] for r in rows}
   extra=[r for r in benchmark_rows() if r['id'] not in primary_ids and not (HERE/category/args.family/stem(r)).exists()]
   random.Random(salt+':remaining-questions').shuffle(extra)
   rows=rows+extra
  for row in rows:
   if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-240:return
   with (HERE/'locks'/args.family/(category+'_'+stem(row)+'.lock')).open('a') as lock:
    try:fcntl.flock(lock,fcntl.LOCK_EX|(fcntl.LOCK_NB if phase=='full' else 0))
    except BlockingIOError:continue
    dest=HERE/category/args.family/stem(row)
    if dest.exists():continue
    base=salt+':measured:'+row['id']
    if phase=='timing':
     methods=['check_refine','adaptive_refine','fusion'];random.Random('349-order:'+args.family+':'+row['id']).shuffle(methods);modes={}
     for method in methods:
      e=Executor(pair,row,base+':'+method,corpora)
      try:
       if method=='check_refine':v=e.check()
       elif method=='adaptive_refine':v=e.adaptive(policy)
       else:
        tick=time.perf_counter();answer=e.fusion();v=dict(answer=answer,trace=e.trace,wall_seconds=time.perf_counter()-tick)
       modes[method]=v
      finally:e.close()
     reused=False
    else:
     e=Executor(pair,row,base+':adaptive',corpora)
     try:
      adaptive=e.adaptive(policy);check=e.check_result
     finally:e.close()
     reused=check is not None
     if check is None:
      e=Executor(pair,row,base+':standalone-check',corpora)
      try:check=e.check()
      finally:e.close()
     modes=dict(check_refine=check,adaptive_refine=adaptive)
    atomic(dest,dict(id=row['id'],dataset=row['dataset'],family=args.family,modes=modes,complete=True,
      no_online_reference_or_teacher=True,actual_conditional_execution=True,all_six_routes_warmed=True,
      warm_record=str(warm_path),warm_sha256=sha(warm_path),check_refine_work_shared_with_adaptive=reused,
      standalone_check_is_exact_observed_subexecution=reused,policy_sha256=sha(policy_path(args.family)),
      source_config_sha256=sha(config_path(args.family)),host=socket.gethostname(),job=os.environ.get('SLURM_JOB_ID')))
    print(json.dumps(dict(id=row['id'],family=args.family,phase=phase,complete=True)),flush=True)
 finally:pair.pool.shutdown();pair.cache_pool.shutdown()


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['smoke','full','timing']);p.add_argument('--family',required=True);p.add_argument('--batch',type=int,default=0);p.add_argument('--batches',type=int,default=1);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=4);p.add_argument('--endpoint',required=True);main(p.parse_args())
