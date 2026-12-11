"""One-time independent confirmation after a hash-bound policy freeze."""
import argparse,json,hashlib,time,os
import numpy as np
from systems.b244_supported_raw_text_editor.collect import ROOT,HERE,SOURCE
BASE=HERE;HERE=BASE/'confirmation'
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
KEYS=['correct','factually_correct','complete']
def prepare():
 assert (BASE/'FROZEN.json').exists();gold={r['question_id']:r for r in read(SOURCE/'splits/confirmation/diagnostic.jsonl')};req={};mapping={};fh=hashlib.sha256((BASE/'FROZEN.json').read_bytes()).hexdigest()
 for f in ['q3','q35']:
  paths=sorted((BASE/'fresh'/f).glob('*.json'));assert len(paths)==200
  for p in paths:
   r=json.loads(p.read_text());assert r['freeze_sha256']==fh;control=json.loads((ROOT/'experiments/b235_sealed_fresh_controls/sealed_controls'/f/p.name).read_text());g=gold[r['id']]
   for arm,text in [('joint',control['joint_answer']),('reference',control['reference_answer']),('controller',r['answer'])]:
    uid=key(r['id'],text);mapping[f+'::'+arm+'::'+r['id']]=uid;req[uid]=dict(uid=uid,id=r['id'],question=g['question'],reference=g['reference_answer'],draft=text)
 write(HERE/'teacher/primary_inputs.jsonl',sorted(req.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(freeze_sha256=fh,confirmation_used=True,policy_changes_after_unblinding_forbidden=True,questions_each=200,created_unix=time.time()))
def report():
 m=json.loads((HERE/'teacher/MAP.json').read_text());out={}
 for f in ['q3','q35']:
  rows=[json.loads(p.read_text()) for p in sorted((BASE/'fresh'/f).glob('*.json'))];scores={a:np.array([[int(json.loads((HERE/'teacher/primary'/(m[f+'::'+a+'::'+r['id']]+'.json')).read_text())['judge'][k]) for k in KEYS] for r in rows]) for a in ['joint','reference','controller']};c=scores['controller'];floor=np.maximum(scores['joint'].sum(0),scores['reference'].sum(0)-2);out[f]=dict(percent={a:dict(zip(KEYS,(100*v.mean(0)).tolist())) for a,v in scores.items()},delta_vs_joint_counts=(c-scores['joint']).sum(0).tolist(),delta_vs_reference_counts=(c-scores['reference']).sum(0).tolist(),point_quality_qualified=bool((c.sum(0)>=floor).all() and (c.sum(0)>scores['joint'].sum(0)).any()),refinements=sum(not r['keep'] for r in rows),questions=200)
 atomic(HERE/'QUALITY_RESULTS.json',dict(families=out,confirmation_used=True,policy_frozen_before_labels=True,point_not_population_noninferiority=True,cost_and_paired_sensitivity_pending=True,verified_success=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','report','judge']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=2);a=p.parse_args()
 if a.phase=='judge':
  import systems.b164_cheap_first_native.grade as shared
  shared.HERE=HERE;shared.judge(a)
 else:globals()[a.phase]()
