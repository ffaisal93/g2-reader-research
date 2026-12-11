"""Training-only oracle opportunity audit: safe answer prefixes before drift."""
import argparse,hashlib,json,os,re,time
import numpy as np
from pathlib import Path
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');HERE=ROOT/'experiments/b221_prefix_completion_audit';SOURCE=ROOT/'experiments/b156_native_source_clean_policy';BANK=ROOT/'experiments/b194_joint_reuse_value';KEYS=['correct','factually_correct','complete']
def prepare():
 gold={r['question_id']:r for r in read(SOURCE/'splits/fit/diagnostic.jsonl')};ids=sorted([json.loads(p.read_text())['id'] for p in (ROOT/'experiments/b183_joint_cheap_control/records/q3').glob('*.json')],key=lambda q:hashlib.sha256(('prefix-completion221'+q).encode()).hexdigest())[:16];requests={};states=[]
 for f in ['q3','q35']:
  for q in ids:
   r=json.loads((BANK/'states/fit'/f/(hashlib.sha256(q.encode()).hexdigest()+'.json')).read_text());text=r['joint_answer'];cuts=[m.end() for m in re.finditer(r'\n\s*\n',text) if len(text[:m.end()].strip())>=30][:6];cuts=sorted(set([*cuts,len(text)]))
   for i,end in enumerate(cuts):
    prefix=text[:end].strip();uid=key(q,prefix);requests[uid]=dict(uid=uid,id=q,question=gold[q]['question'],reference=gold[q]['reference_answer'],draft=prefix);states.append(dict(id=q,family=f,source_group_id=r['source_group_id'],boundary=i,chars=len(prefix),full_chars=len(text.strip()),is_full=end==len(text),uid=uid,full_uid=key(q,text)))
 for uid in requests:
  dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
  for root in ['b217_selected_expert_pairs','b216_identity_search','b220_search_conditioned_joint','b194_joint_reuse_value','b191_joint_first_value']:
   src=ROOT/'experiments'/root/'teacher/primary'/(uid+'.json')
   if src.exists():
    if not dest.exists():os.link(src,dest)
    break
 write(HERE/'STATES.jsonl',states);write(HERE/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/PREPARATION.json',dict(training_questions_each=16,unique_prefixes=len(requests),new_grades=sum(not (HERE/'teacher/primary'/(u+'.json')).exists() for u in requests),confirmation_used=False));print((HERE/'teacher/PREPARATION.json').read_text(),flush=True)
def report():
 states=read(HERE/'STATES.jsonl');out={}
 for f in ['q3','q35']:
  rows=[r for r in states if r['family']==f];groups={q:[r for r in rows if r['id']==q] for q in sorted(set(r['id'] for r in rows))};direct=[];oracle=[];fractions=[];cases=[]
  for q,items in groups.items():
   grade=lambda r:json.loads((HERE/'teacher/primary'/(r['uid']+'.json')).read_text())['judge'];full=next(r for r in items if r['is_full']);fg=grade(full);eligible=[r for r in items if all(grade(r)[k] for k in KEYS)];chosen=min(eligible,key=lambda r:r['chars']) if eligible else full;cg=grade(chosen);direct.append([int(fg[k]) for k in KEYS]);oracle.append([int(cg[k]) for k in KEYS]);fractions.append(chosen['chars']/max(1,full['chars']));cases.append(dict(id=q,full_grade=fg,selected_grade=cg,selected_boundary=chosen['boundary'],character_fraction=fractions[-1]))
  out[f]=dict(questions=len(groups),direct_percent=dict(zip(KEYS,(100*np.array(direct).mean(0)).tolist())),oracle_percent=dict(zip(KEYS,(100*np.array(oracle).mean(0)).tolist())),earlier_safe_prefix_cases=sum(v<1 for v in fractions),mean_character_fraction=float(np.mean(fractions)),cases=cases)
 atomic(HERE/'RESULTS.json',dict(families=out,training_only=True,oracle_uses_gold_grades=True,not_a_deployable_controller=True,no_hardware_cost_claim=True,confirmation_used=False,scope='Opportunity audit only; retained prefix must be independently learned/calibrated before any inference claim. One manually inspected CAL case suggested truncation-sensitive judging, so apparent repairs require source-level audit.'))
def workflow():
 from systems.b159_native_refinement_value.workflow import submit
 prepare();job=None
 while job is None:
  job=submit(str(HERE/'frontier/grade.sbatch'),[0])
  if job is None:time.sleep(25)
 atomic(HERE/'GRADE_JOB.json',dict(job=job))
 while not all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in read(HERE/'teacher/primary_inputs.jsonl')):time.sleep(25)
 report()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','report','workflow','judge']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);a=p.parse_args()
 if a.phase=='judge':
  import systems.b164_cheap_first_native.grade as shared
  shared.HERE=HERE;shared.judge(a)
 else:globals()[a.phase]()
