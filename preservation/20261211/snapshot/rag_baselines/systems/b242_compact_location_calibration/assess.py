import argparse,json,os,time
import numpy as np
from systems.b242_compact_location_calibration.run import ROOT,HERE,SOURCE
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
KEYS=['correct','factually_correct','complete']
ARMS=dict(joint='joint_answer',focused='focused_answer',identity='identity_answer',compact='answer')
def prepare():
 gold={r['question_id']:r for r in read(SOURCE/'splits/calibration/diagnostic.jsonl')};req={};mapping={}
 for f in ['q3','q35']:
  paths=list((HERE/'records'/f).glob('*.json'));assert len(paths)==128,(f,len(paths))
  for p in paths:
   r=json.loads(p.read_text());g=gold[r['id']]
   for arm,field in ARMS.items():
    text=r[field].strip() or r['joint_answer'];uid=key(r['id'],text);mapping[f+'::'+arm+'::'+r['id']]=uid;req[uid]=dict(uid=uid,id=r['id'],question=g['question'],reference=g['reference_answer'],draft=text)
 for uid in req:
  dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
  for name in ['b239_selective_source_grounding','b236_tolerant_location_calibration','b230_masked_keep_edit_solver','b223_identity_search_calibration','b217_selected_expert_pairs','b194_joint_reuse_value']:
   src=ROOT/'experiments'/name/'teacher/primary'/(uid+'.json')
   if src.exists():
    if not dest.exists():os.link(src,dest)
    break
 write(HERE/'teacher/primary_inputs.jsonl',sorted(req.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(calibration_only=True,confirmation_used=False,new_grades=sum(not (HERE/'teacher/primary'/(u+'.json')).exists() for u in req)))
def report():
 m=json.loads((HERE/'teacher/MAP.json').read_text());out={}
 for f in ['q3','q35']:
  rows=[json.loads(p.read_text()) for p in (HERE/'records'/f).glob('*.json')];g={a:np.array([[int(json.loads((HERE/'teacher/primary'/(m[f+'::'+a+'::'+r['id']]+'.json')).read_text())['judge'][k]) for k in KEYS] for r in rows]) for a in ARMS};v=g['compact'];out[f]=dict(percent={a:dict(zip(KEYS,(100*x.mean(0)).tolist())) for a,x in g.items()},delta_vs_identity_counts=(v-g['identity']).sum(0).tolist(),delta_vs_focused_counts=(v-g['focused']).sum(0).tolist(),delta_vs_joint_counts=(v-g['joint']).sum(0).tolist(),passes_floor=bool((v.sum(0)>=np.maximum(g['joint'].sum(0),g['focused'].sum(0))-.01*len(rows)).all()),mean_location_tokens=float(np.mean([r['location'].get('output_tokens',r['location'].get('generated_tokens',0)) for r in rows])))
 atomic(HERE/'RESULTS.json',dict(families=out,calibration_only=True,confirmation_used=False,actual_cost_not_measured=True,verified_success=False))
def workflow():
 from systems.b159_native_refinement_value.workflow import submit
 while not all(len(list((HERE/'records'/f).glob('*.json')))==128 for f in ['q3','q35']):time.sleep(15)
 prepare();j=None
 while j is None:
  j=submit(str(HERE/'frontier/grade.sbatch'),[0])
  if j is None:time.sleep(20)
 atomic(HERE/'GRADE_JOB.json',dict(job=j))
 while not all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in read(HERE/'teacher/primary_inputs.jsonl')):time.sleep(20)
 report()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','report','workflow','judge']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);a=p.parse_args()
 if a.phase=='judge':
  import systems.b164_cheap_first_native.grade as shared
  shared.HERE=HERE;shared.judge(a)
 else:globals()[a.phase]()
