"""Frozen reference-based primary rubric; model/method identities hidden."""
import argparse,hashlib,json,os
from types import SimpleNamespace
from systems.b268_dual_verified_cached_solver.data import HERE,ROOT,SOURCE,BANK
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key

def prepare():
 gold={r['question_id']:r for r in read(SOURCE/'splits/calibration/diagnostic.jsonl')};requests={};mapping={}
 for family in ['q3','q35']:
  for mode in ['public','trained']:
   paths=sorted((HERE/'calibration'/family/mode).glob('*.json'));assert len(paths)==128
   for path in paths:
    r=json.loads(path.read_text());g=gold[r['id']];uid=key(r['id'],r['edit_answer']);requests[uid]=dict(uid=uid,id=r['id'],question=g['question'],draft=r['edit_answer'],reference=g['reference_answer']);mapping[family+'::'+mode+'::'+r['id']]=uid
 for uid in requests:
  old=BANK/'teacher/primary'/(uid+'.json');dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
  if old.exists() and not dest.exists():os.link(old,dest)
 write(HERE/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(unique_edit_answers=len(requests),anonymous=True,same_primary_rubric=True,only_training_validation_questions=True,teacher_not_online=True))

def judge(a):
 import systems.b156_native_source_clean_policy.teacher as original
 original.HERE=HERE;original.judge(SimpleNamespace(endpoint='http://127.0.0.1:8000/v1/chat/completions',shard_index=a.shard_index,num_shards=a.num_shards,input_tag='',span_preflight=False))
 # Reuse the already warm OFFLINE teacher for a distinct, frozen-source audit.
 # The coordinator first freezes the policy from primary grades. No new labels
 # feed back into that decision or into student weights.
 import time
 deadline=float(os.environ.get('SLURM_JOB_END_TIME','0'))
 if deadline>0:
  while not (HERE/'source_audit/PROTOCOL.json').exists() and time.time()<deadline-90:time.sleep(2)
  if (HERE/'source_audit/PROTOCOL.json').exists() and time.time()<deadline-60:
   from systems.b268_dual_verified_cached_solver.source_audit import judge as source_judge
   source_judge(a)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=4);a=p.parse_args();prepare() if a.phase=='prepare' else judge(a)
