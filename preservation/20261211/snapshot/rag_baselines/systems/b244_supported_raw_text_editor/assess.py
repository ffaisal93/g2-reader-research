import argparse,json,math,os,time
import numpy as np
from systems.b244_supported_raw_text_editor.data import ROOT,HERE,SOURCE,KEYS
from systems.b156_native_source_clean_policy.native import atomic,read,write
from systems.b138_state_aware_cascade.canonical import key

def prepare():
 gold={r['question_id']:r for r in read(SOURCE/'splits/calibration/diagnostic.jsonl')};req={};mapping={}
 for f in ['q3','q35']:
  paths=list((HERE/'calibration'/f).glob('*.json'));assert len(paths)==128
  for p in paths:
   r=json.loads(p.read_text());original=json.loads((ROOT/'experiments/b194_joint_reuse_value/states/calibration'/f/p.name).read_text());g=gold[r['id']]
   for arm,text in [('joint',r['joint_answer']),('reference',original['reference_answer'].strip() or r['joint_answer'])]+[(a,r['policies'][a]['edit_answer']) for a in ['public','adapter']]:
    uid=key(r['id'],text);mapping[f+'::'+arm+'::'+r['id']]=uid;req[uid]=dict(uid=uid,id=r['id'],question=g['question'],reference=g['reference_answer'],draft=text)
 for uid in req:
  dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
  for name in ['b242_compact_location_calibration','b230_masked_keep_edit_solver','b228_fused_keep_edit_solver','b217_selected_expert_pairs','b194_joint_reuse_value']:
   src=ROOT/'experiments'/name/'teacher/primary'/(uid+'.json')
   if src.exists():
    if not dest.exists():os.link(src,dest)
    break
 write(HERE/'teacher/primary_inputs.jsonl',sorted(req.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(calibration_only=True,confirmation_used=False,new_grades=sum(not (HERE/'teacher/primary'/(u+'.json')).exists() for u in req)))
def report():
 m=json.loads((HERE/'teacher/MAP.json').read_text());out={}
 for f in ['q3','q35']:
  rows=[json.loads(p.read_text()) for p in sorted((HERE/'calibration'/f).glob('*.json'))];g={a:np.array([[int(json.loads((HERE/'teacher/primary'/(m[f+'::'+a+'::'+r['id']]+'.json')).read_text())['judge'][k]) for k in KEYS] for r in rows]) for a in ['joint','reference','public','adapter']};results={}
  for policy in ['public','adapter']:
   scores=np.array([r['policies'][policy]['score'] for r in rows]);same=np.array([r['policies'][policy]['edit_answer'].strip()==r['joint_answer'].strip() for r in rows]);values=np.unique(scores[~same]);ts=[-math.inf]+[(a+b)/2 for a,b in zip(values[:-1],values[1:])]+[math.inf];qualified=[]
   for t in ts:
    use=(scores>t)&~same;v=np.where(use[:,None],g[policy],g['joint']);counts=v.sum(0);floor=np.maximum(g['joint'].sum(0),g['reference'].sum(0)-.01*len(rows))
    if (counts>=floor).all() and (counts>g['joint'].sum(0)).any():qualified.append(dict(threshold='always_edit' if t==-math.inf else 'always_keep' if t==math.inf else float(t),edit_count=int(use.sum()),counts=counts.tolist(),percent=dict(zip(KEYS,(100*v.mean(0)).tolist())),delta_vs_joint_counts=(v-g['joint']).sum(0).tolist(),delta_vs_reference_counts=(v-g['reference']).sum(0).tolist()))
   results[policy]=dict(best_quality_qualified=max(qualified,key=lambda c:(c['counts'][0],sum(c['counts']),-c['edit_count'])) if qualified else None,all_edit_percent=dict(zip(KEYS,(100*g[policy].mean(0)).tolist())),blank_or_identical_edits=int(same.sum()),thresholds_tested=len(ts))
  out[f]=dict(controls={a:dict(zip(KEYS,(100*g[a].mean(0)).tolist())) for a in ['joint','reference']},policies=results)
 atomic(HERE/'RESULTS.json',dict(families=out,calibration_only=True,confirmation_used=False,actual_keep_stopping_runtime_not_measured=True,verified_success=False))
def workflow():
 from systems.b159_native_refinement_value.workflow import submit
 while not all(len(list((HERE/'calibration'/f).glob('*.json')))==128 for f in ['q3','q35']):time.sleep(20)
 prepare();j=None
 while j is None:
  j=submit(str(HERE/'frontier/primary.sbatch'),[0,1])
  if j is None:time.sleep(20)
 atomic(HERE/'PRIMARY_JOB.json',dict(job=j))
 while not all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in read(HERE/'teacher/primary_inputs.jsonl')):time.sleep(20)
 report()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','report','workflow','judge']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=2);a=p.parse_args()
 if a.phase=='judge':
  import systems.b164_cheap_first_native.grade as shared
  shared.HERE=HERE;shared.judge(a)
 else:globals()[a.phase]()
