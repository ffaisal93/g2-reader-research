"""Identical native five-role DAG; optional component graph replay only."""
import argparse,os
from multiprocessing.connection import Connection
from systems.b156_native_source_clean_policy.runtime import EarlyPair
from systems.b249_component_graph_decode.graphs import Manager

def worker(a):
 from systems.b138_state_aware_cascade.runner import Reader
 reader=Reader(a.family,a.model);manager=Manager(reader.model);manager.enable(False)
 conn=Connection(a.worker_fd);conn.send(dict(ready=True,mask=os.environ['HIP_VISIBLE_DEVICES']))
 while True:
  cmd=conn.recv()
  if cmd is None:break
  try:
   if 'graph_mode' in cmd:
    manager.enable(cmd['graph_mode']);conn.send(dict(ready=True));continue
   cmd.pop('cancellable',None);result=reader.generate(**cmd);conn.send(dict(value=result))
  except Exception as e:conn.send(dict(error=repr(e)));raise

class Pair(EarlyPair):
 def __init__(self,family,model,gpus):
  super().__init__(family,model,gpus,worker_module='systems.b250_exact_parallel_graph.runtime')
 def mode(self,enabled):
  for conn in self.conns:conn.send(dict(graph_mode=enabled))
  for conn in self.conns:
   value=conn.recv();assert value.get('ready'),value

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--worker-fd',type=int);p.add_argument('--flag-fd',type=int);worker(p.parse_args())
