"""Same frozen reference-conditioned rubric; grade finals and both direct drafts."""
import argparse,concurrent.futures,fcntl,os,time
from systems.b349_updated_refine_suite.common import *


def main(args):
 from systems.b339_complete_model_suite.teacher import primary_key,primary
 from systems.b294_matched_fusion_control.grade import judge_module
 system=judge_module().SYSTEM;gold={r['question_id']:r for r in read(HERE/'GOLD.jsonl')}
 partial=os.environ.get('B349_PARTIAL_GRADE')=='1'
 rows=benchmark_rows()[args.batch::(int(os.environ.get('B349_PARTIAL_GRADE_SHARDS','1')) if partial else 8)]
 def one(row):
  for f in MODELS:
   if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-150:return
   path=HERE/'benchmark'/f/stem(row)
   if partial and not path.exists():continue
   r=json.loads(path.read_text());c=r['modes']['check_refine']
   bodies={v['answer'] for v in r['modes'].values()}|set(c['drafts'].values())
   reference=gold[row['id']]['reference_answer']
   for body in sorted(bodies):
    name=primary_key(row,body)+'.json';dest=HERE/'benchmark_teacher/primary'/name
    with (HERE/'benchmark_teacher'/('label_'+name+'.lock')).open('a') as lock:
     fcntl.flock(lock,fcntl.LOCK_EX)
     if dest.exists():continue
     prompt='Candidate type: final_answer\nQuestion: '+row['question']+'\nReference answer: '+reference+'\nCandidate:\n'+body
     expected=hashlib.sha256((system+prompt).encode()).hexdigest()
     for experiment in ['b347_visual_text_confirmation','b348_selected_draft_refinement','b339_complete_model_suite','b345_candidate_checker_retraining','b344_check_refine_candidate_pilot']:
      cached=ROOT/'experiments'/experiment/'teacher/primary'/name
      if not cached.exists():continue
      value=json.loads(cached.read_text())
      if value.get('prompt_sha256')==expected and value.get('finish_reason','stop')=='stop' and all(type(value.get('judge',{}).get(k)) is bool for k in KEYS):
       os.link(cached,dest);break
     primary(args.endpoint,row,reference,body,dest)
 with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(one,rows))
 if partial:return
 for row in rows:
  for f in MODELS:
   r=json.loads((HERE/'benchmark'/f/stem(row)).read_text());bodies={v['answer'] for v in r['modes'].values()}|set(r['modes']['check_refine']['drafts'].values())
   for body in bodies:
    p=HERE/'benchmark_teacher/primary'/(primary_key(row,body)+'.json')
    if not p.exists():return
    assert all(type(json.loads(p.read_text())['judge'].get(k)) is bool for k in KEYS)
 atomic(HERE/'benchmark_teacher'/('COMPLETE_'+str(args.batch)+'.json'),dict(complete=True))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--batch',type=int,required=True);p.add_argument('--endpoint',required=True);main(p.parse_args())
