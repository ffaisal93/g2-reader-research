"""Real fallback outcomes for teacher-checked within-question draft interventions."""
import argparse,hashlib,json,os
from pathlib import Path
from systems.b260_observed_candidate_selection.features import measure,ROOT,SOURCE,BANK
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
HERE=ROOT/'experiments/b261_measured_recovery_augmentation'

def collect(a):
 from systems.b138_state_aware_cascade.runner import Reader
 from systems.b139_shared_prefix_controller.run import BASE_SYSTEM,answer
 from systems.b256_graph_evidence_probe.run import GraphChecker
 reader=None;checker=None
 rows=[r for r in read(ROOT/'experiments/b252_contrastive_evidence_edits/ACCEPTED_PAIRS.jsonl') if r['family']==a.family]
 for row in rows[a.shard_index::a.num_shards]:
  dest=HERE/'records'/a.family/(row['id']+'.json')
  if dest.exists():continue
  if reader is None:reader=Reader(a.family,a.model)
  state=json.loads((BANK/'states/fit'/a.family/(hashlib.sha256(row['source_question_id'].encode()).hexdigest()+'.json')).read_text());draft=row['negative_draft'];ground=state['stages']['ground']['answer']
  user='Original question:\n'+row['question']+'\n\nDirect answer draft from images and supporting text:\n'+draft+'\n\nGrounded visual evidence note:\n'+ground
  generation=reader.generate(BASE_SYSTEM,user,cap=512)[0]
  observed=dict(state,joint_answer=draft,reference_answer=answer(generation['answer']),stages=dict(state['stages'],solve=generation))
  if checker is None:checker=GraphChecker(str(ROOT.parent/'models/cross-encoder-nli-deberta-v3-small'))
  features=measure(checker,row,observed)
  atomic(dest,dict(id=row['id'],source_question_id=row['source_question_id'],source_group_id=row['source_group_id'],family=a.family,question=row['question'],draft=draft,refined=observed['reference_answer'],generation=generation,measurement=features,ground_reused_because_ground_prompt_has_no_draft=True,training_only=True))
  print(json.dumps(dict(id=row['id'],family=a.family,complete=True)),flush=True)

def prepare(a=None):
 pairs=read(ROOT/'experiments/b252_contrastive_evidence_edits/ACCEPTED_PAIRS.jsonl');gold={r['question_id']:r for r in read(SOURCE/'splits/fit/diagnostic.jsonl')};requests={};mapping={}
 for row in pairs:
  r=json.loads((HERE/'records'/row['family']/(row['id']+'.json')).read_text());g=gold[r['source_question_id']]
  r['measurement'].pop('no_future_solver_answer_in_features',None)
  r['measurement']['solver_answer_observed_before_selection']=True
  atomic(HERE/'records'/row['family']/(row['id']+'.json'),r)
  for arm,field in [('joint','draft'),('full','refined')]:
   uid=key(r['source_question_id'],r[field]);requests[uid]=dict(uid=uid,id=r['source_question_id'],question=g['question'],draft=r[field],reference=g['reference_answer']);mapping[r['family']+'::'+r['id']+'::'+arm]=uid
 for uid in requests:
  old=BANK/'teacher/primary'/(uid+'.json');dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
  if old.exists() and not dest.exists():os.link(old,dest)
 write(HERE/'teacher/primary_inputs.jsonl',list(requests.values()));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/MAP.json',mapping)

def judge(a):
 import systems.b164_cheap_first_native.grade as shared
 shared.HERE=HERE;shared.judge(a)

def build(a=None):
 mapping=json.loads((HERE/'teacher/MAP.json').read_text());out=[];counts={}
 for row in read(ROOT/'experiments/b252_contrastive_evidence_edits/ACCEPTED_PAIRS.jsonl'):
  r=json.loads((HERE/'records'/row['family']/(row['id']+'.json')).read_text());grades={}
  for arm in ['joint','full']:
   v=json.loads((HERE/'teacher/primary'/(mapping[r['family']+'::'+r['id']+'::'+arm]+'.json')).read_text())['judge'];grades[arm]=[int(v[k]) for k in ['correct','factually_correct','complete']]
  r['grades']=grades;out.append(r);d=counts.setdefault(r['family'],dict(rows=0,any_repair=0,any_harm=0,corruption_still_fully_correct=0));d['rows']+=1;d['any_repair']+=int(any(b>a for a,b in zip(grades['joint'],grades['full'])));d['any_harm']+=int(any(b<a for a,b in zip(grades['joint'],grades['full'])));d['corruption_still_fully_correct']+=int(all(grades['joint']))
 write(HERE/'AUGMENTATION.jsonl',out);atomic(HERE/'DATA_AUDIT.json',dict(families=counts,no_eval_records=True,route_outcomes_measured_not_assumed=True,synthetic_draft_interventions_not_new_human_questions=True))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['collect','prepare','judge','build']);p.add_argument('--family');p.add_argument('--model');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();globals()[a.phase](a)
