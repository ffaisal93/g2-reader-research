import json,os,time
import numpy as np
from systems.b224_source_coherent_draft.run import HERE,ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
KEYS=['correct','factually_correct','complete']
def prepare():
 gold={r['question_id']:r for r in read(SOURCE/'splits/fit/diagnostic.jsonl')};requests={};mapping={}
 for f in ['q3','q35']:
  paths=list((HERE/'records'/f).glob('*.json'));assert len(paths)==32
  for p in paths:
   r=json.loads(p.read_text());g=gold[r['id']]
   for arm,text in [('source_coherent_joint',r['answer']),('joint',r['joint_control']),('focused',r['focused_control'])]:
    uid=key(r['id'],text);mapping[f+'::'+arm+'::'+r['id']]=uid;requests[uid]=dict(uid=uid,id=r['id'],question=g['question'],reference=g['reference_answer'],draft=text)
 for uid in requests:
  dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
  for e in ['b217_selected_expert_pairs','b216_identity_search','b210_direct_localization','b207_grounding_granularity','b202_planned_source_refiner','b194_joint_reuse_value','b191_joint_first_value']:
   src=ROOT/'experiments'/e/'teacher/primary'/(uid+'.json')
   if src.exists():
    if not dest.exists():os.link(src,dest)
    break
 write(HERE/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(training_only=True,confirmation_used=False))
def report():
 m=json.loads((HERE/'teacher/MAP.json').read_text());out={}
 for f in ['q3','q35']:
  ids=sorted(json.loads(p.read_text())['id'] for p in (HERE/'records'/f).glob('*.json'));scores={a:np.array([[int(json.loads((HERE/'teacher/primary'/(m[f+'::'+a+'::'+q]+'.json')).read_text())['judge'][k]) for k in KEYS] for q in ids]) for a in ['joint','focused','source_coherent_joint']};out[f]=dict(percent={a:dict(zip(KEYS,(100*v.mean(0)).tolist())) for a,v in scores.items()},delta_vs_joint_counts=(scores['source_coherent_joint']-scores['joint']).sum(0).tolist(),delta_vs_focused_counts=(scores['source_coherent_joint']-scores['focused']).sum(0).tolist())
 atomic(HERE/'RESULTS.json',dict(families=out,training_only=True,confirmation_used=False,actual_one_call_pipeline_cost_not_measured=True))
def workflow():
 while not all(len(list((HERE/'records'/f).glob('*.json')))==32 for f in ['q3','q35']):time.sleep(25)
 prepare()
 from systems.b159_native_refinement_value.workflow import submit
 j=None
 while j is None:
  j=submit(str(HERE/'frontier/grade.sbatch'),[0])
  if j is None:time.sleep(20)
 atomic(HERE/'GRADE_JOB.json',dict(job=j))
 while not all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in read(HERE/'teacher/primary_inputs.jsonl')):time.sleep(25)
 report()
if __name__=='__main__':workflow()
