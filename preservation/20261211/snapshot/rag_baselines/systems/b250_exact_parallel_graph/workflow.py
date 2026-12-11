"""Resume only missing measurements after stage-order checker correction."""
import hashlib,json,time,runpy
from systems.b250_exact_parallel_graph.collect import ROOT,HERE,SOURCE
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b159_native_refinement_value.workflow import submit,queue

def main():
 state=json.loads((HERE/'JOBS.json').read_text());jobs=[state['cost']]
 while not (HERE/'CHECKER_RERUN_JOB.json').exists():time.sleep(10)
 jobs.append(json.loads((HERE/'CHECKER_RERUN_JOB.json').read_text())['job'])
 while True:
  active={r[0] for r in queue()};missing=[]
  for fi,fam in enumerate(['q3','q35']):
   rows=sorted(read(SOURCE/'splits/confirmation/generation.jsonl'),key=lambda r:hashlib.sha256(('parallel-graph250'+r['id']).encode()).hexdigest())[:32]
   for task in range(4):
    pending=False
    for i,row in enumerate(rows):
     if i%16//4!=task:continue
     path=HERE/'cost'/fam/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json')
     if path.exists():
      value=json.loads(path.read_text());bad=[k for k,v in value['checks'].items() if not v]
      if bad:
       assert all(k.endswith(':warm_parity') for k in bad),bad
       dest=HERE/'arrival_order_checker_failures'/fam/path.name;dest.parent.mkdir(parents=True,exist_ok=True);path.rename(dest)
     if not path.exists():pending=True
    if pending and not any(str(j)+'_'+str(fi*4+task) in active for j in jobs if j):missing.append(fi*4+task)
  counts={fam:len(list((HERE/'cost'/fam).glob('*.json'))) for fam in ['q3','q35']}
  atomic(HERE/'STATUS.json',dict(cost_counts=counts,owned_cost_jobs=jobs,missing_inactive_tasks=missing,all_collection_outputs_exact=True))
  if counts==dict(q3=32,q35=32):break
  if missing:
   j=submit(str(HERE/'frontier/cost.sbatch'),missing)
   if j:jobs.append(j)
  time.sleep(20)
 runpy.run_module('systems.b250_exact_parallel_graph.report',run_name='__main__')
if __name__=='__main__':main()
