import argparse,json,os,time
import numpy as np
from systems.b233_tolerant_location_action.run import ROOT,HERE,SOURCE
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
KEYS=['correct','factually_correct','complete'];ARMS=['joint','focused','identity','parser_only','ids_only']
def prepare():
 gold={r['question_id']:r for r in read(SOURCE/'splits/fit/diagnostic.jsonl')};req={};mapping={}
 for f in ['q3','q35']:
  paths=list((HERE/'records'/f).glob('*.json'));assert len(paths)==32
  for p in paths:
   r=json.loads(p.read_text());g=gold[r['id']]
   for arm,text in [('joint',r['joint_answer']),('focused',r['focused_answer']),('identity',r['identity_control']),*[(a,r['arms'][a]['answer']) for a in ['parser_only','ids_only']]]:
    text=text.strip() or r['joint_answer'];uid=key(r['id'],text);mapping[f+'::'+arm+'::'+r['id']]=uid;req[uid]=dict(uid=uid,id=r['id'],question=g['question'],reference=g['reference_answer'],draft=text)
 for uid in req:
  dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
  for name in ['b227_direct_search_request','b224_source_coherent_draft','b217_selected_expert_pairs','b216_identity_search','b194_joint_reuse_value','b191_joint_first_value']:
   src=ROOT/'experiments'/name/'teacher/primary'/(uid+'.json')
   if src.exists():
    if not dest.exists():os.link(src,dest)
    break
 write(HERE/'teacher/primary_inputs.jsonl',sorted(req.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(training_only=True,confirmation_used=False,new_grades=sum(not (HERE/'teacher/primary'/(u+'.json')).exists() for u in req)))
def report():
 m=json.loads((HERE/'teacher/MAP.json').read_text());out={}
 for f in ['q3','q35']:
  rows=[json.loads(p.read_text()) for p in (HERE/'records'/f).glob('*.json')];g={a:np.array([[int(json.loads((HERE/'teacher/primary'/(m[f+'::'+a+'::'+r['id']]+'.json')).read_text())['judge'][k]) for k in KEYS] for r in rows]) for a in ARMS};out[f]=dict(percent={a:dict(zip(KEYS,(100*v.mean(0)).tolist())) for a,v in g.items()},delta_vs_identity_counts={a:(g[a]-g['identity']).sum(0).tolist() for a in ['parser_only','ids_only']},delta_vs_original_focused_counts={a:(g[a]-g['focused']).sum(0).tolist() for a in ['parser_only','ids_only']},ids_only_mean_location_tokens=float(np.mean([r['arms']['ids_only']['location']['output_tokens'] for r in rows])),ids_only_all_pages_fallback=sum(r['arms']['ids_only']['location']['answer'].strip().upper()=='NONE' for r in rows),exact_g_s_reuse={a:sum(r['arms'][a].get('exact_ground_solver_reuse',False) for r in rows) for a in ['parser_only','ids_only']})
 atomic(HERE/'RESULTS.json',dict(families=out,training_only=True,confirmation_used=False,actual_end_to_end_cost_not_measured=True,historical_results_unchanged=True))
def workflow():
 from systems.b159_native_refinement_value.workflow import submit
 while not all(len([p for p in (HERE/'records'/f).glob('*.json') if set(json.loads(p.read_text()).get('arms',{}))>={'parser_only','ids_only'}])==32 for f in ['q3','q35']):time.sleep(20)
 prepare();shared=ROOT/'experiments/b230_masked_keep_edit_solver/GRADE_JOB.json'
 if shared.exists():atomic(HERE/'SHARED_TEACHER_JOB.json',json.loads(shared.read_text()))
 else:
  j=None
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
