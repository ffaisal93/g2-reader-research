"""Grade only previously unlabelled saved answers with the unchanged anonymous rubric."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,os,time,argparse
from systems.b339_complete_model_suite.teacher import primary
R=Path(__file__).resolve().parents[2];H=R/'experiments/b360_answer_transition_audit'
def main(a):
 requests=[json.loads(l) for l in (H/'INPUTS.jsonl').read_text().splitlines()]
 rows={r['id']:r for r in map(json.loads,(R/'experiments/b339_complete_model_suite/INPUTS.jsonl').read_text().splitlines())}
 gold={r['question_id']:r for r in map(json.loads,(R/'experiments/b322_scope_fullbenchmark/DIAGNOSTIC.jsonl').read_text().splitlines())}
 assigned=requests[a.shard::a.shards]
 def one(r):
  row=rows[r['question_id']];assert row['question']==gold[row['id']]['question']
  dest=H/'teacher/primary'/(r['id']+'.json')
  for retry in range(4):
   try:primary(a.endpoint,row,gold[row['id']]['reference_answer'],r['answer'],dest);break
   except Exception:
    if retry==3:raise
    time.sleep(2*(retry+1))
  value=json.loads(dest.read_text());assert all(type(value['judge'].get(k)) is bool for k in ['correct','factually_correct','complete'])
 with ThreadPoolExecutor(max_workers=16) as pool:
  for i,_ in enumerate(pool.map(one,assigned),1):
   if i%32==0 or i==len(assigned):print(json.dumps(dict(shard=a.shard,done=i,total=len(assigned))),flush=True)
 (H/('COMPLETE_'+str(a.shard)+'.json')).write_text(json.dumps(dict(complete=True,n=len(assigned),job=os.environ.get('SLURM_JOB_ID')))+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--endpoint',required=True);p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,default=8);main(p.parse_args())
