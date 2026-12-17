"""Prefetch initial evidence before the clock; retain all graph-internal work after it."""
import importlib,json,time
from pathlib import Path
from systems.b361_matched_all_method_timing.common import *

def run_prepared(planner,row,clock=time.perf_counter):
 initial_start=clock();initial=planner.retriever(row['question'],row['id']);initial_seconds=clock()-initial_start
 original=planner.retriever;first=True
 def retrieve(*args,**kwargs):
  nonlocal first
  if first:
   assert args[0]==row['question'] and args[1]==row['id'],'Unexpected initial graph retrieval'
   first=False;return initial
  return original(*args,**kwargs)
 planner.retriever=retrieve
 start=clock();error=None
 try:answer=planner.run(row)
 except RuntimeError as exc:
  if 'DAG' not in str(exc):raise
  answer='';error=str(exc)
 finally:planner.retriever=original
 elapsed=clock()-start
 assert not first,'Planner did not consume its initial evidence'
 return dict(answer=answer,wall_seconds=elapsed,initial_retrieval_seconds=initial_seconds,model_format_failure=error,
  initial_retrieval_outside_timer=True,nested_retrieval_inside_timer=True)

class GraphRunner:
 def __init__(self,family,endpoint,encoder):
  import numpy as np
  name=GRAPHS[family]
  # Bootstrap installs the same pinned author code and isolated graph dependencies.
  importlib.import_module('systems.'+name+'.bootstrap')
  from systems.b361_matched_all_method_timing.offline_cache import prime
  self.tokenizer_cache=prime()
  self.module=importlib.import_module('systems.'+name+'.online')
  backend=importlib.import_module('systems.'+name+'.backend');backend.HERE=HERE
  self.runtime=backend.Runtime(endpoint,family);self.runtime.encoder=encoder;self.family=family
  t=time.perf_counter();folder=ROOT/'experiments'/name/'graph/3'
  self.snapshot=(json.loads((folder/'nodes.json').read_text()),np.load(folder/'embeddings.npy',mmap_mode='r'))
  self.load_seconds=time.perf_counter()-t
 def execute(self,row,salt):
  self.runtime.trace=[];self.runtime.salt=salt
  t=time.perf_counter();graph=self.module.induced_graph(*self.snapshot,row,self.runtime);bind_seconds=time.perf_counter()-t
  folder=HERE/'online_traces'/self.family/hashlib.sha256(salt.encode()).hexdigest()
  planner=self.module.Planner(self.runtime,graph,folder);planner.allowed=set(row['allowed_documents']);planner.dataset=row['dataset']
  result=run_prepared(planner,row)
  result.update(trace=self.runtime.trace,retrievals=planner.retrievals,dag_attempts=planner.dag_attempts,
    pool_binding_seconds=bind_seconds,graph_load_seconds_excluded=self.load_seconds,
    warm_query_total_seconds=bind_seconds+result['initial_retrieval_seconds']+result['wall_seconds'],
    source_pool_filter=True,neighbor_filter=True,cache_salt=salt,initial_evidence_retrievals=1,
    offline_graph=GRAPHS[self.family],offline_graph_not_rebuilt=True)
  return result
