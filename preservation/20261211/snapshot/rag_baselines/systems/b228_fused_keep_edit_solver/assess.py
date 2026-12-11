import argparse,json,os,time
import numpy as np
from systems.b228_fused_keep_edit_solver.data import ROOT,HERE,SOURCE,BANK,KEYS
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
from systems.b201_decision_value.train import labels

def prepare():
 gold={r['question_id']:r for r in read(SOURCE/'splits/calibration/diagnostic.jsonl')};req={};mapping={}
 for f in ['q3','q35']:
  paths=sorted((HERE/'calibration'/f).glob('*.json'));assert len(paths)==128
  for p in paths:
   r=json.loads(p.read_text());g=gold[r['id']]
   for arm,text in [('joint',r['joint_answer']),*[(policy,r['policies'][policy]['edit_answer']) for policy in ['public','adapter']]]:
    uid=key(r['id'],text);mapping[f+'::'+arm+'::'+r['id']]=uid;req[uid]=dict(uid=uid,id=r['id'],question=g['question'],reference=g['reference_answer'],draft=text)
 for uid in req:
  dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
  for name in ['b217_selected_expert_pairs','b219_matched_pair_selector','b223_identity_search_calibration','b194_joint_reuse_value','b191_joint_first_value']:
   src=ROOT/'experiments'/name/'teacher/primary'/(uid+'.json')
   if src.exists():
    if not dest.exists():os.link(src,dest)
    break
 write(HERE/'teacher/primary_inputs.jsonl',sorted(req.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(calibration_only=True,confirmation_used=False,new_grades=sum(not (HERE/'teacher/primary'/(u+'.json')).exists() for u in req)))
def report():
 m=json.loads((HERE/'teacher/MAP.json').read_text());out={}
 for f in ['q3','q35']:
  paths=sorted((HERE/'calibration'/f).glob('*.json'));rows=[json.loads(p.read_text()) for p in paths];states=[json.loads((BANK/'states/calibration'/f/p.name).read_text()) for p in paths];strong=[json.loads((ROOT/'experiments/b194_joint_reuse_value/states/calibration'/f/p.name).read_text()) for p in paths];sg=labels(ROOT/'experiments/b194_joint_reuse_value','calibration',f,strong);j=sg[:,0];floor=np.maximum(j.sum(0),sg[:,1].sum(0))-.01*len(rows);refgpu=sum(r['generation']['generation_gpu_seconds']+sum(v['generation_gpu_seconds'] for v in r['continuation_trace']) for r in strong);refwall=sum(max(r['generation']['wall_seconds'],sum(v['wall_seconds'] for v in r['continuation_trace'][:3]))+r['continuation_trace'][3]['wall_seconds'] for r in strong);family={}
  for policy in ['public','adapter']:
   edits=np.array([[int(json.loads((HERE/'teacher/primary'/(m[f+'::'+policy+'::'+r['id']]+'.json')).read_text())['judge'][k]) for k in KEYS] for r in rows]);score=np.array([r['policies'][policy]['score'] for r in rows]);unique=np.unique(score);options=[]
   for tau in [1e30,-1e30,*((unique[:-1]+unique[1:])/2).tolist()]:
    use=score>tau;v=np.where(use[:,None],edits,j);delta=(v-j).sum(0)
    if (v.sum(0)<floor).any() or (delta<0).any() or delta.sum()<=0:continue
    solver_gpu=np.array([r['policies'][policy]['generation']['generation_gpu_seconds'] if u else r['policies'][policy]['prefill_gpu_seconds']+.05 for r,u in zip(rows,use)]);solver_wall=np.array([r['policies'][policy]['generation']['wall_seconds'] if u else r['policies'][policy]['prefill_response_seconds']+.05 for r,u in zip(rows,use)]);basegpu=np.array([s['generation']['generation_gpu_seconds']+sum(t['generation_gpu_seconds'] for t in s['continuation_trace'][:-1]) for s in states]);basewall=np.array([max(s['generation']['wall_seconds'],sum(t['wall_seconds'] for t in s['continuation_trace'][:-1])) for s in states]);gpu=(basegpu+solver_gpu).sum();wall=(basewall+solver_wall).sum()
    if gpu<=.95*refgpu and wall<=.95*refwall:options.append(dict(threshold=float(tau),edits=int(use.sum()),quality_percent=dict(zip(KEYS,(100*v.mean(0)).tolist())),delta_vs_joint_counts=delta.tolist(),delta_vs_reference_counts=(v-sg[:,1]).sum(0).tolist(),forecast_gpu_saving_percent=float(100*(1-gpu/refgpu)),forecast_response_saving_percent=float(100*(1-wall/refwall)),forecast_gpu_sum=float(gpu)))
   best=max(options,key=lambda r:(r['delta_vs_joint_counts'][0],sum(r['delta_vs_joint_counts']),-r['forecast_gpu_sum'])) if options else None
   family[policy]=dict(qualified_calibration=best,all_edit_quality_percent=dict(zip(KEYS,(100*edits.mean(0)).tolist())),branch_schema_success=sum(r['policies'][policy]['schema_first_token_b'] for r in rows),actual_full_pipeline_cost_not_measured=True)
  out[f]=family
 atomic(HERE/'RESULTS.json',dict(families=out,confirmation_used=False,calibration_only=True,keep_cost_forecast_is_prefill_interval_plus50ms_not_actual_execution=True,verified_success=False))
def workflow():
 from systems.b159_native_refinement_value.workflow import submit
 while not all(len(list((HERE/'calibration'/f).glob('*.json')))==128 for f in ['q3','q35']):
  if not (HERE/'GRADE_JOB.json').exists() and min(len(list((HERE/'calibration'/f).glob('*.json'))) for f in ['q3','q35'])>=100:
   j=submit(str(HERE/'frontier/grade.sbatch'),[0])
   if j:atomic(HERE/'GRADE_JOB.json',dict(job=j,prewarmed_before_final_inputs=True))
  time.sleep(20)
 prepare();j=json.loads((HERE/'GRADE_JOB.json').read_text())['job'] if (HERE/'GRADE_JOB.json').exists() else None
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
  extra=ROOT/'experiments/b227_direct_search_request'
  if (extra/'teacher/PREPARATION.json').exists():
   shared.HERE=extra;shared.judge(a)
  shared.HERE=HERE;shared.judge(a)
 else:globals()[a.phase]()
