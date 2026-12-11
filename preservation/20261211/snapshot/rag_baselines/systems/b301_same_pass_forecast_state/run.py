"""Read-only natural J-generation states; no initial verification forward.

Reuse exact earlier J states where available. Regenerate missing states with a
norm hook only, not vocabulary-sized output logits. Every J must reproduce its
already frozen answer. One native-feature preflight per allocation checks the
hook against Reader's original same-pass feature implementation/cache.
"""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
from systems.b139_shared_prefix_controller.run import context
HERE=ROOT/'experiments/b301_same_pass_forecast_state';DATA=ROOT/'experiments/b297_expert_readout_repair';EXTRA=ROOT/'experiments/b298_expanded_source_calibration';BANK=ROOT/'experiments/b194_joint_reuse_value'

def prepare():
 blocked=set(json.loads((ROOT/'experiments/b296_actual_expert_training/teacher/WITHHELD_QUESTIONS.json').read_text())['ids'])
 for family in ['q3','q35','gemma4_e4b']:
  rows=[]
  for r in read(DATA/'inputs'/(family+'.jsonl'))+read(EXTRA/'inputs'/(family+'.jsonl')):
   if r.get('split')=='fit' and r['id'] in blocked:continue
   rows.append(dict(id=r['id'],question=r['question'],candidate_pages=r['candidate_pages'],policy_chunks=r['policy_chunks'],expected_joint=r['answers']['joint'],split=r.get('split','extra_calibration'),source_pool=r.get('source_pool','fit'),curriculum=r['curriculum'],source_group_id=r['source_group_id'],stratum=r['stratum']))
  assert len(rows)==432 and len({r['id'] for r in rows})==432;write(HERE/'inputs'/(family+'.jsonl'),rows)
 atomic(HERE/'PROTOCOL.json',dict(n_per_model=432,fit=234,old_validation=128,clean_extra_calibration=70,no_new_questions=True,no_weight_updates=True,feature='Original final language norm prompt/last/mean generation vectors, no uncertainty/logit extraction. Only the actually generated J is an input.',new_generations='Only missing J-state replays, requiring byte-exact frozen J answers.',exact_native_qwen_state_reuse=True,not_actual_serving_cost=True,why='Action-gain prediction can run from the already produced draft state without an extra initial source-verification pass; late source verification remains available after one alternative.'))
 print('432 J-only inputs/model,234 FIT; no future answers in feature input.')

def cached(family,row):
 p=BANK/'states'/row['source_pool']/family/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json')
 if not p.exists() or not p.with_suffix('.npz').exists():return None
 v=json.loads(p.read_text())
 if v.get('joint_answer')!=row['expected_joint'] or not v.get('generation',{}).get('same_pass_features'):return None
 z=np.load(p.with_suffix('.npz'));h=z['hidden'].astype(np.float32);assert h.ndim==1 and len(h)%3==0 and np.isfinite(h).all();return h,p

def generate(reader,row):
 state={}
 def hook(module,args,output):
  t=(output[0] if isinstance(output,tuple) else output)[:,-1,:].detach().float()
  if 'prompt' not in state:state['prompt']=t.clone();state['total']=torch.zeros_like(t);state['steps']=0
  else:state['total'].add_(t);state['steps']+=1
  state['last']=t.clone()
 handle=reader.norm.register_forward_hook(hook)
 try:v=reader.generate(VISUAL_PRIORITY,'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']),row['candidate_pages'],cap=512,features=False)[0]
 finally:handle.remove()
 h=torch.cat([state['prompt'],state['last'],state['total']/max(state['steps'],1)],-1).squeeze(0).cpu().numpy();assert v['answer']==row['expected_joint'],'J-state capture changed the frozen actual actor answer';assert np.isfinite(h).all();return h,v

def collect(a):
 from systems.b138_state_aware_cascade.runner import Reader
 allrows=read(HERE/'inputs'/(a.family+'.jsonl'));rows=allrows[a.shard_index::a.num_shards];reader=None
 for row in rows:
  stem=hashlib.sha256(row['id'].encode()).hexdigest();dest=HERE/'features'/a.family/(stem+'.json');identity=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()
  if dest.exists():assert json.loads(dest.read_text())['input_sha256']==identity;continue
  old=cached(a.family,row)
  if old is None:
   if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-65:return
   if reader is None:
    reader=Reader(a.family,a.model);control=next((r for r in allrows if cached(a.family,r) is not None),row);expected=cached(a.family,control)
    if expected is None:
     v,h,_=reader.generate(VISUAL_PRIORITY,'Question: '+control['question']+'\n\nRetrieved supporting text chunks:\n'+context(control['policy_chunks']),control['candidate_pages'],cap=512,features=True);assert v['answer']==control['expected_joint'];expected=(h,None)
    actual,_=generate(reader,control);assert np.array_equal(actual,expected[0]),'Minimal norm hook differs from the original same-pass states'
   h,v=generate(reader,row);origin=dict(regenerated_joint_byte_exact=True,minimal_norm_hook_preflight_exact=True,generation=v)
  else:h,p=old;origin=dict(exact_prior_joint_state_reuse=True,origin=str(p),origin_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),origin_features_sha256=hashlib.sha256(p.with_suffix('.npz').read_bytes()).hexdigest())
  dest.parent.mkdir(parents=True,exist_ok=True)
  with dest.with_suffix('.npz.tmp').open('wb') as f:np.savez(f,hidden=h)
  dest.with_suffix('.npz.tmp').replace(dest.with_suffix('.npz'));atomic(dest,dict(id=row['id'],family=a.family,input_sha256=identity,feature_file_sha256=hashlib.sha256(dest.with_suffix('.npz').read_bytes()).hexdigest(),joint_only_no_future_answer_input=True,no_new_quality_target=True,**origin));print(json.dumps(dict(id=row['id'],family=a.family,state=True)),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','collect']);p.add_argument('--family');p.add_argument('--model');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=32);a=p.parse_args();prepare() if a.phase=='prepare' else collect(a)
