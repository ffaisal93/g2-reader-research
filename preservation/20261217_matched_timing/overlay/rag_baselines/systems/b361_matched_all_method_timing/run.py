import argparse,fcntl,os,random,socket,time,traceback
from systems.b361_matched_all_method_timing.common import *

def execution(row,method,phase,family,baseline,learned,graph,nonce):
 salt='361:'+phase+':'+family+':'+row['id']+':'+method+':'+nonce
 baseline.cache_salt=learned.cache_salt=salt
 if method=='g2_reader':value=graph.execute(row,salt)
 elif method=='check_refine':value=learned.scope(row)
 elif method=='adaptive_refine':value=learned.execute_policy(row)
 elif method=='joint':
  from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
  from systems.b139_shared_prefix_controller.run import context
  tick=time.perf_counter();v=baseline.call(0,'joint',VISUAL_PRIORITY,'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']),row['candidate_pages'],512)
  value=dict(answer=v['answer'],trace=[v],wall_seconds=time.perf_counter()-tick)
 else:value=baseline.execute(row,method)
 for stage in value['trace']:stage.pop('hidden',None)
 value.update(cache_salt=salt,clock_boundary='warm_answering_after_initial_evidence_retrieval',initial_retrieval_excluded=True,
  conditional_retrieval_included=True,all_checker_work_included=True,no_online_reference_or_teacher=True)
 return value

def main(a):
 from systems.b334_bge7.run import Baselines
 from systems.b334_bge7.retrieval import Corpus
 from systems.b339_complete_model_suite.critic import make_pair
 from systems.b361_matched_all_method_timing.graph import GraphRunner
 protocol=json.loads((HERE/'MANIFEST.json').read_text());assert sha(HERE/'INPUTS.jsonl')==protocol['input_sha256']
 rows=[r for r in assigned(a.family,a.batch,a.worker) if not (HERE/'full'/a.family/stem(r)).exists()]
 if a.max_questions:rows=rows[:a.max_questions]
 if not rows:return
 baseline=Baselines(a.endpoint,{});learned=make_pair(a.family,a.endpoint);learned.baselines=baseline;corpora={}
 def bind(row):
  if row['dataset'] not in corpora:corpora[row['dataset']]=Corpus(row['dataset'])
  baseline.indexes[row['dataset']]=corpora[row['dataset']].for_pool(row['allowed_documents']);baseline.previous.indexes=baseline.indexes
 bind(rows[0]);graph=GraphRunner(a.family,a.endpoint,Corpus.encoder)
 job=os.environ.get('SLURM_JOB_ID','local');nonce=job+':'+str(a.batch)+':'+str(a.worker);warm_path=HERE/'warm'/a.family/(job+'_'+str(a.batch)+'_'+str(a.worker)+'.json')
 try:
  warm={}
  for method in METHODS:
   warm[method]=execution(rows[0],method,'warm',a.family,baseline,learned,graph,nonce)
   print(json.dumps(dict(phase='warm',method=method,seconds=warm[method]['wall_seconds'])),flush=True)
  atomic(warm_path,dict(question=rows[0]['id'],methods=warm,excluded_from_measurement=True,all_methods_explicitly_warmed=True))
  warm_seconds=sum(v['wall_seconds'] for v in warm.values())
  row_budget=max(180.,1.25*warm_seconds+60.)
  for row in rows:
   if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-row_budget:break
   with (HERE/'locks'/a.family/(stem(row)+'.lock')).open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX);dest=HERE/'full'/a.family/stem(row)
    if dest.exists():continue
    partial=HERE/'partial'/a.family/stem(row);modes=json.loads(partial.read_text()) if partial.exists() else {}
    if modes and any(v.get('job')!=job or v.get('host')!=socket.gethostname() or v.get('worker')!=a.worker or v.get('warmup_sha256')!=sha(warm_path) for v in modes.values()):
     atomic(HERE/'partial_history'/a.family/(stem(row)+'.'+str(time.time_ns())+'.json'),modes);modes={}
    bind(row);order=list(METHODS);random.Random('361:'+a.family+':'+row['id']).shuffle(order)
    for method in order:
     if method in modes:continue
     value=execution(row,method,'measured',a.family,baseline,learned,graph,nonce)
     value.update(warmup_record=str(warm_path),warmup_sha256=sha(warm_path),job=job,host=socket.gethostname(),worker=a.worker,allocated_gpus_per_worker=2*MODELS[a.family]['tp'])
     modes[method]=value;atomic(partial,modes)
     print(json.dumps(dict(phase='measured',id=row['id'],method=method,seconds=value['wall_seconds'])),flush=True)
    atomic(dest,dict(id=row['id'],dataset=row['dataset'],family=a.family,modes=modes,complete=True,no_online_reference_or_teacher=True,
     source_config_sha256=sha(config_path(a.family)),route_policy_sha256=sha(policy_path(a.family)),method_order=order))
    row_budget=max(180.,1.25*max(warm_seconds,sum(v['wall_seconds'] for v in modes.values()))+60.)
 finally:
  baseline.pool.shutdown(wait=True);learned.pool.shutdown(wait=True);learned.cache_pool.shutdown(wait=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--batch',type=int,required=True);p.add_argument('--worker',type=int,required=True);p.add_argument('--endpoint',required=True);p.add_argument('--max-questions',type=int,default=0);main(p.parse_args())
