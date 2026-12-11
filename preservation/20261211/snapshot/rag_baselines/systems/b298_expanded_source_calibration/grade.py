"""Frozen primary outcomes for clean train/dev calibration controls only."""
import argparse,hashlib,json,os,time
from types import SimpleNamespace
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
from systems.b294_matched_fusion_control.grade import judge_module
HERE=ROOT/'experiments/b298_expanded_source_calibration'
OLD=ROOT/'experiments/b282_frozen_source_pool_check'

def prepare():
 gold={r['question_id']:r for r in read(HERE/'DIAGNOSTIC.jsonl')};requests={};mapping={};mod=judge_module();groups=0;reused=0
 for family in ['q3','q35','gemma4_e4b']:
  for row in read(HERE/'inputs'/(family+'.jsonl')):
   p=HERE/'records'/family/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json')
   if not p.exists():continue
   v=json.loads(p.read_text())
   if not v.get('complete'):continue
   groups+=1;g=gold[row['id']];assert g['question']==row['question']
   for arm,text in v['answers'].items():
    uid=key(row['id'],text);requests[uid]=dict(uid=uid,id=row['id'],question=row['question'],draft=text,reference=g['reference_answer']);mapping[family+'::'+arm+'::'+row['id']]=uid
 for uid,r in requests.items():
  dest=HERE/'teacher/primary'/(uid+'.json')
  if dest.exists():continue
  if not r['draft'].strip():atomic(dest,dict(uid=uid,judge=dict(correct=False,factually_correct=False,complete=False,rationale='Empty candidate.'),deterministic_empty=True));continue
  prompt='Candidate type: final_answer\nQuestion: '+r['question']+'\nReference answer: '+r['reference']+'\nCandidate:\n'+r['draft'];sha=hashlib.sha256((mod.SYSTEM+prompt).encode()).hexdigest()
  for parent in [OLD,ROOT/'experiments/b286_representative_training_actors',ROOT/'experiments/b194_joint_reuse_value']:
   old=parent/'teacher/primary'/(uid+'.json')
   if old.exists() and json.loads(old.read_text()).get('prompt_sha256')==sha:dest.parent.mkdir(parents=True,exist_ok=True);os.link(old,dest);reused+=1;break
 write(HERE/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(complete_groups=groups,expected_groups=3*len(gold),unique=len(requests),new_exact_prompt_reuses=reused,all_labels_are_calibration_not_weight_targets=True,public_train_dev_only=True,main_eval_grader_unchanged=True));print(json.dumps(dict(groups=groups,expected=3*len(gold),requests=len(requests),new_reuse=reused)),flush=True)

def judge(a):
 import systems.b156_native_source_clean_policy.teacher as base
 base.HERE=HERE
 # Reuse this already loaded offline service for any actor tail that finishes
 # during grading. Never wait indefinitely for new generation allocations.
 for cycle in range(4):
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-90:return
  base.judge(SimpleNamespace(endpoint='http://127.0.0.1:8000/v1/chat/completions',shard_index=0,num_shards=1,input_tag='',span_preflight=False))
  before=json.loads((HERE/'teacher/PREPARATION.json').read_text())['complete_groups'];prepare();state=json.loads((HERE/'teacher/PREPARATION.json').read_text());rows=read(HERE/'teacher/primary_inputs.jsonl');missing=sum(not (HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in rows)
  if not missing and state['complete_groups']==state['expected_groups']:return
  if not missing and state['complete_groups']==before:time.sleep(10);prepare()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge']);a=p.parse_args();prepare() if a.phase=='prepare' else judge(a)
