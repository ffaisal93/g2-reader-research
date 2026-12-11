"""Finish a small number of missing final-answer labels on a running judge."""
import argparse,fcntl
from systems.b349_updated_refine_suite.common import *
from systems.b339_complete_model_suite.teacher import primary_key,primary

def main():
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--endpoint',required=True);a=p.parse_args()
 gold={r['question_id']:r['reference_answer'] for r in read(HERE/'GOLD.jsonl')};count=0
 for row in benchmark_rows():
  path=HERE/'benchmark'/a.family/stem(row)
  if not path.exists():continue
  answer=json.loads(path.read_text())['modes']['check_refine']['answer'];name=primary_key(row,answer)+'.json';dest=HERE/'benchmark_teacher/primary'/name
  if dest.exists():continue
  with (HERE/'benchmark_teacher'/('label_'+name+'.lock')).open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   if dest.exists():continue
   primary(a.endpoint,row,gold[row['id']],answer,dest);count+=1
 print(json.dumps(dict(family=a.family,new_labels=count)),flush=True)
if __name__=='__main__':main()
