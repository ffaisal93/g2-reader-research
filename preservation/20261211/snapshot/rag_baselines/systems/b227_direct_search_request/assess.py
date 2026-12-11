import argparse,json,os,time
import numpy as np
from systems.b227_direct_search_request.run import HERE,ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
KEYS=['correct','factually_correct','complete']
def prepare():
 gold={r['question_id']:r for r in read(SOURCE/'splits/fit/diagnostic.jsonl')};requests={};mapping={}
 for f in ['q3','q35']:
  paths=list((HERE/'records'/f).glob('*.json'));assert len(paths)==32
  for p in paths:
   r=json.loads(p.read_text());g=gold[r['id']]
   for arm,text in [('identity',r['arms']['direct_locate']['answer'].strip() or r['joint_answer']),('joint',r['joint_answer']),('focused',r['four_role_answer'].strip() or r['joint_answer'])]:
    uid=key(r['id'],text);mapping[f+'::'+arm+'::'+r['id']]=uid;requests[uid]=dict(uid=uid,id=r['id'],question=g['question'],reference=g['reference_answer'],draft=text)
 for uid in requests:
  dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
  for e in ['b217_selected_expert_pairs','b216_identity_search','b209_calibrated_page_budget','b194_joint_reuse_value','b191_joint_first_value']:
   src=ROOT/'experiments'/e/'teacher/primary'/(uid+'.json')
   if src.exists():
    if not dest.exists():os.link(src,dest)
    break
 write(HERE/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(training_only=True,confirmation_used=False,new_grades=sum(not (HERE/'teacher/primary'/(u+'.json')).exists() for u in requests)))
def report():
 m=json.loads((HERE/'teacher/MAP.json').read_text());out={}
 for f in ['q3','q35']:
  rows=[json.loads(p.read_text()) for p in sorted((HERE/'records'/f).glob('*.json'))];scores={a:np.array([[int(json.loads((HERE/'teacher/primary'/(m[f+'::'+a+'::'+r['id']]+'.json')).read_text())['judge'][k]) for k in KEYS] for r in rows]) for a in ['joint','focused','identity']};out[f]=dict(percent={a:dict(zip(KEYS,(100*v.mean(0)).tolist())) for a,v in scores.items()},delta_vs_joint_counts=(scores['identity']-scores['joint']).sum(0).tolist(),delta_vs_focused_counts=(scores['identity']-scores['focused']).sum(0).tolist(),same_ground_solver_inputs=sum(r['arms']['direct_locate'].get('exact_ground_solver_input_reuse',False) for r in rows),passes_point_floor=bool((scores['identity'].sum(0)>=scores['focused'].sum(0)-.01*len(rows)).all()))
 atomic(HERE/'RESULTS.json',dict(families=out,training_only=True,confirmation_used=False,actual_parallel_pipeline_cost_not_measured=True))
def workflow():
 from systems.b159_native_refinement_value.workflow import submit
 while not all(len(list((HERE/'records'/f).glob('*.json')))==32 for f in ['q3','q35']):time.sleep(20)
 prepare();j=None
 while j is None:
  j=submit(str(HERE/'frontier/grade.sbatch'),[0])
  if j is None:time.sleep(20)
 atomic(HERE/'GRADE_JOB.json',dict(job=j))
 while not all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in read(HERE/'teacher/primary_inputs.jsonl')):time.sleep(20)
 report()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['workflow','prepare','report','judge']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);a=p.parse_args()
 if a.phase=='judge':
  import systems.b164_cheap_first_native.grade as shared
  shared.HERE=HERE;shared.judge(a)
 else:globals()[a.phase]()
