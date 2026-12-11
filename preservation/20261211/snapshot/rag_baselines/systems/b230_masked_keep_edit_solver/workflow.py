"""Reuse the frozen keep/edit assessment for both termination-loss controls."""
import argparse,json,os,time
from pathlib import Path
from systems.b228_fused_keep_edit_solver.data import ROOT
from systems.b156_native_source_clean_policy.native import read,write,atomic
HERE=ROOT/'experiments/b230_masked_keep_edit_solver';VARIANTS=['masked','normalized']
def complete():return all(len(list((HERE/'calibration'/f/v).glob('*.json')))==128 for f in ['q3','q35'] for v in VARIANTS)
def prepare():
 import systems.b228_fused_keep_edit_solver.assess as shared
 requests={};primary=HERE/'teacher/primary';primary.mkdir(parents=True,exist_ok=True)
 for p in (ROOT/'experiments/b228_fused_keep_edit_solver/teacher/primary').glob('*.json'):
  dest=primary/p.name
  if not dest.exists():os.link(p,dest)
 for v in VARIANTS:
  folder=HERE/'variants'/v;teacher=folder/'teacher';teacher.mkdir(parents=True,exist_ok=True)
  if not (teacher/'primary').exists():(teacher/'primary').symlink_to(primary,target_is_directory=True)
  for f in ['q3','q35']:
   for p in (HERE/'calibration'/f/v).glob('*.json'):
    dest=folder/'calibration'/f/p.name;dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():os.link(p,dest)
  shared.HERE=folder;shared.prepare()
  for r in read(teacher/'primary_inputs.jsonl'):requests[r['uid']]=r
 write(HERE/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/PREPARATION.json',dict(calibration_only=True,confirmation_used=False,unique_requests=len(requests),new_grades=sum(not (primary/(u+'.json')).exists() for u in requests),variants=VARIANTS,common_canonical_grade_store=True))
def report():
 import systems.b228_fused_keep_edit_solver.assess as shared
 out={}
 for v in VARIANTS:
  shared.HERE=HERE/'variants'/v;shared.report();out[v]=json.loads((shared.HERE/'RESULTS.json').read_text())
 atomic(HERE/'RESULTS.json',dict(variants=out,confirmation_used=False,calibration_only=True,actual_pipeline_cost_not_measured=True,verified_success=False))
def workflow():
 from systems.b159_native_refinement_value.workflow import submit
 while not complete():
  if not (HERE/'GRADE_JOB.json').exists() and min(len(list((HERE/'calibration'/f/v).glob('*.json'))) for f in ['q3','q35'] for v in VARIANTS)>=100:
   j=submit(str(HERE/'frontier/grade.sbatch'),[0])
   if j:atomic(HERE/'GRADE_JOB.json',dict(job=j,prewarmed=True))
  time.sleep(20)
 prepare();j=json.loads((HERE/'GRADE_JOB.json').read_text())['job'] if (HERE/'GRADE_JOB.json').exists() else None
 while j is None:
  j=submit(str(HERE/'frontier/grade.sbatch'),[0])
  if j is None:time.sleep(20)
 atomic(HERE/'GRADE_JOB.json',dict(job=j))
 while not all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in read(HERE/'teacher/primary_inputs.jsonl')):time.sleep(20)
 report()
def resume():
 from systems.b159_native_refinement_value.workflow import submit,queue
 jobs=[json.loads((HERE/'JOB.json').read_text())['job']];history=[]
 while not complete():
  active=queue();need=[]
  for i in range(4):
   f=['q3','q35'][i//2];v=VARIANTS[i%2]
   if len(list((HERE/'calibration'/f/v).glob('*.json')))==128:continue
   if any(r[0]==j+'_'+str(i) for r in active for j in jobs):continue
   assert (HERE/'adapters'/f/v/'TRAINING_COMPLETE.json').exists(),'Training failure; inspect before retry.'
   need.append(i)
  if need:
   j=submit(str(HERE/'frontier/train.sbatch'),need)
   if j:jobs.append(j);history.append(dict(job=j,tasks=need,skip_completed_training=True));atomic(HERE/'RESUMPTIONS.json',history)
  time.sleep(15)
 atomic(HERE/'COLLECTION_COMPLETE.json',dict(additional_training_epochs=0,resumptions=history))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['workflow','resume','prepare','report','judge']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);a=p.parse_args()
 if a.phase=='judge':
  import systems.b164_cheap_first_native.grade as shared
  extra=ROOT/'experiments/b233_tolerant_location_action'
  if (extra/'teacher/PREPARATION.json').exists():shared.HERE=extra;shared.judge(a)
  shared.HERE=HERE;shared.judge(a)
 else:globals()[a.phase]()
