import argparse,json,os,time
import numpy as np
from systems.b234_tail_location_instruction.run import ROOT,HERE,SOURCE
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
KEYS=['correct','factually_correct','complete'];ARMS=['joint','focused','parser','ids','tail']
def prepare():
 gold={r['question_id']:r for r in read(SOURCE/'splits/fit/diagnostic.jsonl')};req={};mapping={}
 for f in ['q3','q35']:
  for p in (HERE/'qa_records'/f).glob('*.json'):
   r=json.loads(p.read_text());g=gold[r['id']]
   for arm,text in [('joint',r['joint_answer']),('focused',r['focused_answer']),('parser',r['parser_control']),('ids',r['ids_control']),('tail',r['answer'])]:
    text=text.strip() or r['joint_answer'];uid=key(r['id'],text);mapping[f+'::'+arm+'::'+r['id']]=uid;req[uid]=dict(uid=uid,id=r['id'],question=g['question'],reference=g['reference_answer'],draft=text)
 for uid in req:
  dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
  for name in ['b233_tolerant_location_action','b227_direct_search_request','b217_selected_expert_pairs','b194_joint_reuse_value']:
   src=ROOT/'experiments'/name/'teacher/primary'/(uid+'.json')
   if src.exists():
    if not dest.exists():os.link(src,dest)
    break
 write(HERE/'teacher/primary_inputs.jsonl',sorted(req.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(training_only=True,confirmation_used=False,new_grades=sum(not (HERE/'teacher/primary'/(u+'.json')).exists() for u in req)))
def report():
 m=json.loads((HERE/'teacher/MAP.json').read_text());out={}
 for f in ['q3','q35']:
  rows=[json.loads(p.read_text()) for p in (HERE/'qa_records'/f).glob('*.json')];g={a:np.array([[int(json.loads((HERE/'teacher/primary'/(m[f+'::'+a+'::'+r['id']]+'.json')).read_text())['judge'][k]) for k in KEYS] for r in rows]) for a in ARMS};out[f]=dict(percent={a:dict(zip(KEYS,(100*v.mean(0)).tolist())) for a,v in g.items()},delta_vs_ids_counts=(g['tail']-g['ids']).sum(0).tolist(),delta_vs_parser_counts=(g['tail']-g['parser']).sum(0).tolist(),mean_location_tokens=float(np.mean([r['location']['output_tokens'] for r in rows])))
 atomic(HERE/'QA_RESULTS.json',dict(families=out,training_only=True,confirmation_used=False,actual_cost_not_measured=True))
def workflow():
 while not all(len(list((HERE/'qa_records'/f).glob('*.json')))==32 for f in ['q3','q35']):time.sleep(20)
 prepare();shared=ROOT/'experiments/b239_selective_source_grounding/GRADE_JOB.json'
 while not shared.exists():time.sleep(20)
 atomic(HERE/'SHARED_TEACHER_JOB.json',json.loads(shared.read_text()))
 while not all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in read(HERE/'teacher/primary_inputs.jsonl')):time.sleep(20)
 report()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['workflow','prepare','report']);a=p.parse_args();globals()[a.phase]()
