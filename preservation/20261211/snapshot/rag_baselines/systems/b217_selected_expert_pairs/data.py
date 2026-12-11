"""Exact FIT/CAL pairs for selected reading profiles, reusing identical inputs."""
import argparse,hashlib,json,os,time
from pathlib import Path
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b139_shared_prefix_controller.run import PROMPTS,BASE_SYSTEM,answer
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');HERE=ROOT/'experiments/b217_selected_expert_pairs';SOURCE=ROOT/'experiments/b156_native_source_clean_policy';OLD=ROOT/'experiments/b194_joint_reuse_value'

def seed():
 counts={}
 for split in ['fit','calibration']:
  for family in ['q3','q35']:
   for p in sorted((OLD/'states'/split/family).glob('*.json')):
    dest=HERE/'states'/split/family/p.name
    if dest.exists():continue
    old=json.loads(p.read_text());r=dict(old)
    if family=='q35':r.update(producer_profile='planner',exact_input_output_reuse=True)
    elif split=='fit':
     if set(old['selected_pages'])!={'image_1','image_2','image_3','image_4','image_5'}:continue
     r.update(producer_profile='all_five_ground',exact_input_output_reuse=True,stages={k:old['stages'][k] for k in ['ground','solve']},continuation_trace=[old['stages'][k] for k in ['ground','solve']])
    else:
     new=json.loads((ROOT/'experiments/b209_calibrated_page_budget/records'/family/p.name).read_text())['arms']['selected'];stages=old['stages'] if new.get('exact_role_input_reuse') else dict(ground=new['grounding'][0],solve=new['solver']);r.update(producer_profile='all_five_ground',exact_input_output_reuse=True,reference_answer=new['answer'].strip() or old['joint_answer'],stages={k:stages[k] for k in ['ground','solve']},continuation_trace=[stages[k] for k in ['ground','solve']])
    r.update(complete=True,reference_answer_is_generated_not_gold=True,confirmation_used=False);atomic(dest,r)
   counts[split+'::'+family]=len(list((HERE/'states'/split/family).glob('*.json')))
 atomic(HERE/'SEED_AUDIT.json',dict(counts=counts,confirmation_used=False,cache_reuse_requires_identical_ground_and_solver_inputs=True));print(json.dumps(counts),flush=True)

def collect(a):
 from systems.b138_state_aware_cascade.runner import Reader
 reader=None
 for row in sorted(read(SOURCE/'splits/fit/generation.jsonl'),key=lambda r:r['id'])[a.shard_index::8]:
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-100:return
  name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'states/fit/q3'/name
  if dest.exists() and json.loads(dest.read_text()).get('complete'):continue
  old=json.loads((OLD/'states/fit/q3'/name).read_text());r=json.loads(dest.read_text()) if dest.exists() else dict(id=row['id'],family='q3',split='fit',source_group_id=row['source_group_id'],joint_answer=old['joint_answer'],generation=old['generation'],stages={},producer_profile='all_five_ground',complete=False)
  if reader is None:reader=Reader('q3',a.model);reader.generate('','Reply OK.',cap=1)
  if 'ground' not in r['stages']:r['stages']['ground']=reader.generate(PROMPTS['ground'],'Question: '+row['question'],row['candidate_pages'],320)[0];atomic(dest,r)
  if 'solve' not in r['stages']:
   user='Original question:\n'+row['question']+'\n\nDirect answer draft from images and supporting text:\n'+r['joint_answer']+'\n\nGrounded visual evidence note:\n'+r['stages']['ground']['answer'];r['stages']['solve']=reader.generate(BASE_SYSTEM,user,cap=512)[0];atomic(dest,r)
  r.update(reference_answer=answer(r['stages']['solve']['answer']).strip() or r['joint_answer'],continuation_trace=[r['stages'][k] for k in ['ground','solve']],selected_pages=[p['id'] for p in row['candidate_pages']],complete=True,reference_answer_is_generated_not_gold=True,confirmation_used=False);atomic(dest,r);print(json.dumps(dict(id=row['id'],completed=True)),flush=True)

def prepare():
 requests={};mapping={}
 for split,n in [('fit',512),('calibration',128)]:
  gold={r['question_id']:r for r in read(SOURCE/'splits'/split/'diagnostic.jsonl')}
  for f in ['q3','q35']:
   paths=list((HERE/'states'/split/f).glob('*.json'));assert len(paths)==n
   for p in paths:
    r=json.loads(p.read_text());assert r['complete'];g=gold[r['id']]
    from systems.b138_state_aware_cascade.canonical import key
    for arm,text in [('joint',r['joint_answer']),('full',r['reference_answer'].strip() or r['joint_answer'])]:
     uid=key(r['id'],text);mapping[split+'::'+f+'::'+arm+'::'+r['id']]=uid;requests[uid]=dict(uid=uid,id=r['id'],question=g['question'],reference=g['reference_answer'],draft=text)
 roots=['b216_identity_search','b215_balanced_pair_selector','b214_calibrated_discrete_controller','b209_calibrated_page_budget','b210_direct_localization','b207_grounding_granularity','b202_planned_source_refiner','b194_joint_reuse_value','b191_joint_first_value']
 for uid in requests:
  dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
  for root in roots:
   src=ROOT/'experiments'/root/'teacher/primary'/(uid+'.json')
   if src.exists():
    if not dest.exists():os.link(src,dest)
    break
 write(HERE/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(questions_fit_each=512,questions_calibration_each=128,confirmation_used=False,new_grades=sum(not (HERE/'teacher/primary'/(u+'.json')).exists() for u in requests)))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['seed','collect','prepare','judge']);p.add_argument('--model');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);a=p.parse_args()
 if a.phase=='collect':collect(a)
 elif a.phase=='judge':
  import systems.b164_cheap_first_native.grade as shared
  shared.HERE=HERE;shared.judge(a)
  extra=ROOT/'experiments/b220_search_conditioned_joint'
  deadline=float(os.environ.get('SLURM_JOB_END_TIME',time.time()+420))-100
  while not (extra/'teacher/PREPARATION.json').exists() and time.time()<deadline:time.sleep(5)
  if (extra/'teacher/PREPARATION.json').exists():
   shared.HERE=extra;shared.judge(a)
 else:globals()[a.phase]()
