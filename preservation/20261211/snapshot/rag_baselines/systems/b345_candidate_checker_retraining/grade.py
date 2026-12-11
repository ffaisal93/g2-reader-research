import argparse,concurrent.futures,os,time
from systems.b345_candidate_checker_retraining.common import *

def primary(endpoint,row,reference,body,dest):
 from systems.b339_complete_model_suite.teacher import primary as fallback
 if dest.exists():return
 if body.strip():
  from systems.b294_matched_fusion_control.grade import judge_module
  prompt='Candidate type: final_answer\nQuestion: '+row['question']+'\nReference answer: '+reference+'\nCandidate:\n'+body
  expected=hashlib.sha256((judge_module().SYSTEM+prompt).encode()).hexdigest()
  cached=ROOT/'experiments/b339_complete_model_suite/teacher/primary'/dest.name
  if cached.exists():
   value=json.loads(cached.read_text())
   if value.get('prompt_sha256')==expected and value.get('finish_reason','stop')=='stop' and all(type(value['judge'].get(k)) is bool for k in KEYS):
    try:os.link(cached,dest)
    except FileExistsError:pass
    return
 return fallback(endpoint,row,reference,body,dest)

def main(args):
 from systems.b339_complete_model_suite.teacher import primary_key
 gold={r['question_id']:r for r in read(HERE/'GOLD.jsonl')};rows=read(HERE/'INPUTS.jsonl')[args.batch::2]
 def one(row):
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-120:return
  for family in BASE_MODELS:
   bodies=set()
   for v in VARIANTS:
    record=json.loads((HERE/'variant_runs'/v/'full'/family/stem(row)).read_text());bodies.add(record['modes'][v]['answer'])
    assert record['checker_retrained'] and record['reference_blind']
   # Original frozen comparator was generated before the new designs existed.
   old=json.loads((ROOT/'experiments/b339_complete_model_suite/full'/family/stem(row)).read_text());bodies.add(old['modes']['check_refine']['answer'])
   for body in sorted(bodies):primary(args.endpoint,row,gold[row['id']]['reference_answer'],body,HERE/'teacher/primary'/(primary_key(row,body)+'.json'))
 with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(one,rows))
 for row in rows:
  for family in BASE_MODELS:
   for v in VARIANTS:
    record=json.loads((HERE/'variant_runs'/v/'full'/family/stem(row)).read_text());body=record['modes'][v]['answer'];value=json.loads((HERE/'teacher/primary'/(primary_key(row,body)+'.json')).read_text());assert all(type(value['judge'][k]) is bool for k in KEYS)
   old=json.loads((ROOT/'experiments/b339_complete_model_suite/full'/family/stem(row)).read_text())
   value=json.loads((HERE/'teacher/primary'/(primary_key(row,old['modes']['check_refine']['answer'])+'.json')).read_text())
   assert all(type(value['judge'][k]) is bool for k in KEYS)
 atomic(HERE/'teacher'/('COMPLETE_'+str(args.batch)+'.json'),dict(complete=True))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--batch',type=int,required=True);p.add_argument('--endpoint',required=True);main(p.parse_args())
