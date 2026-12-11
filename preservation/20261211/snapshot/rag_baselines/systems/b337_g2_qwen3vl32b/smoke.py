"""Real source graph -> retrieval -> planning -> answer test, with no references."""
import argparse,asyncio,json,os,time
from pathlib import Path
import numpy as np
from systems.b337_g2_qwen3vl32b.driver import HERE,read,atomic,stem
from systems.b337_g2_qwen3vl32b.graph import build,path_for
from systems.b337_g2_qwen3vl32b.backend import Runtime
from systems.b337_g2_qwen3vl32b.online import execute

def barrier(name,worker):
 folder=Path('/tmp')/('g2q354_smoke_'+os.environ['SLURM_JOB_ID'])/name;folder.mkdir(parents=True,exist_ok=True)
 (folder/str(worker)).touch();deadline=time.time()+2400
 while not all((folder/str(i)).exists() for i in range(4)):
  if time.time()>deadline:raise TimeoutError(name+' barrier')
  time.sleep(1)

def main():
 p=argparse.ArgumentParser();p.add_argument('--worker',type=int,required=True);p.add_argument('--endpoint',required=True);a=p.parse_args()
 runtime=Runtime(a.endpoint,'q3vl_32b');documents=read(HERE/'PILOT_DOCUMENTS.jsonl')
 for row in documents[a.worker::4]:asyncio.run(build(row,runtime))
 barrier('graphs',a.worker)
 for row in documents:
  graph=json.loads(path_for(row,'q3vl_32b').read_text());v=np.asarray(graph['embeddings'])
  assert graph['family']=='q3vl_32b' and graph['evolution_iterations']==3 and graph['source_only'] and not graph['query_or_reference_used']
  assert len(graph['nodes'])==len(v)>0 and np.isfinite(v).all() and v.shape[1]==768
 runtime.graph_pool=False
 rows=read(HERE/'SMOKE_INPUTS.jsonl');folder=HERE/'smoke'
 for row in rows[a.worker::4]:
  result=execute(row,runtime,phase='smoke')
  atomic(folder/stem(row),dict(id=row['id'],question=row['question'],family='q3vl_32b',result=result,job=os.environ['SLURM_JOB_ID']))
  assert result['answer'].strip(), 'Empty smoke answer: '+row['id']
  assert not result['model_format_failure'],result['model_format_failure']
  assert result['trace'] and result['retrievals'] and all(r['nodes']<=5 for r in result['retrievals'])
 barrier('answers',a.worker)
 if a.worker==0:
  results=[json.loads((folder/stem(r)).read_text()) for r in rows]
  atomic(HERE/'SMOKE_PASS.json',dict(passed=True,model='Qwen3-VL-32B-Instruct',job=os.environ['SLURM_JOB_ID'],documents=len(documents),questions=len(results),question_ids=[r['id'] for r in rows],nonempty_answers=True,graph_build_retrieve_plan_check_answer=True,no_gold_or_teacher_online=True,unix=time.time(),examples=[dict(id=r['id'],answer=r['result']['answer'],calls=len(r['result']['trace']),wall_seconds=r['result']['wall_seconds']) for r in results]))
  print('Qwen3-VL-32B-Instruct G2 end-to-end smoke PASS',flush=True)
if __name__=='__main__':main()
