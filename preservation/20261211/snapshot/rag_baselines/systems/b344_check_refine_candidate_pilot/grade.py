"""The unchanged reference-conditioned offline judge; score each answer once."""
import argparse,concurrent.futures,os,time
from systems.b344_check_refine_candidate_pilot.common import *

def main(args):
 from systems.b339_complete_model_suite.teacher import primary,primary_key
 rows=read(HERE/'INPUTS.jsonl')[args.batch::2]
 gold={r['question_id']:r for r in read(HERE/'GOLD.jsonl')}
 def one(row):
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-100:return
  for family in MODELS:
   record=json.loads((HERE/'full'/family/stem(row)).read_text());assert record['complete']
   for body in sorted({v['answer'] for v in record['modes'].values()}):
    primary(args.endpoint,row,gold[row['id']]['reference_answer'],body,HERE/'teacher/primary'/(primary_key(row,body)+'.json'))
 with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(one,rows))
 for row in rows:
  for family in MODELS:
   record=json.loads((HERE/'full'/family/stem(row)).read_text())
   for body in {v['answer'] for v in record['modes'].values()}:
    label=json.loads((HERE/'teacher/primary'/(primary_key(row,body)+'.json')).read_text());assert all(type(label['judge'][k]) is bool for k in KEYS)
 atomic(HERE/'teacher'/('COMPLETE_'+str(args.batch)+'.json'),dict(complete=True,answers_deduplicated=True))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--batch',type=int,required=True);p.add_argument('--endpoint',required=True);main(p.parse_args())
