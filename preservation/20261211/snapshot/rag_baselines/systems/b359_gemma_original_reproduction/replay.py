"""Deterministic replay and weight/decision comparisons to the saved experiment."""
import numpy as np
import fcntl
from systems.b359_gemma_original_reproduction.common import *

def compare():
 import torch
 expected=json.loads((BASE/'EXPECTED_ORIGINAL.json').read_text());old=expected['source'];new=json.loads(config_path().read_text())
 errors={}
 for name in ['absolute_head','ranking_head']:
  a=torch.load(old[name],map_location='cpu',weights_only=True);b=torch.load(new[name],map_location='cpu',weights_only=True)
  errors[name]=max(float((a[k]-b[k]).abs().max()) for k in a)
 policy=json.loads(policy_path().read_text());oldtree=expected['policy']['tree'];tree=policy['tree']
 def same(a,b):
  if 'action' in a or 'action' in b:return a.get('action')==b.get('action')
  return a['feature']==b['feature'] and abs(a['threshold']-b['threshold'])<1e-8 and same(a['left'],b['left']) and same(a['right'],b['right'])
 value=dict(track='replay' if os.environ.get('GEMMA_REPRO_TRACK')=='replay' else 'fresh',
  feature_identical=new['feature']==old['feature'],threshold_error=abs(new['threshold']-old['threshold']),
  readout_max_absolute_errors=errors,tree_matches=same(oldtree,tree),original_tree=oldtree,new_tree=tree,
  original_source_threshold=old['threshold'],new_source_threshold=new['threshold'],unix=time.time())
 value['passed']=bool(value['feature_identical'] and value['threshold_error']<1e-8 and max(errors.values())<1e-8 and value['tree_matches'])
 if value['track']=='fresh':
  from safetensors.torch import load_file
  original=ROOT/'experiments/b309_all_expert_source_critic/training'/FAMILY
  trained=HERE/'training'/FAMILY
  a=load_file(str(original/'adapter/adapter_model.safetensors'));b=load_file(str(trained/'adapter/adapter_model.safetensors'))
  value['adapter_tensor_keys_identical']=a.keys()==b.keys()
  value['adapter_max_absolute_error']=max(float((a[k]-b[k]).abs().max()) for k in a) if a.keys()==b.keys() else None
  value['adapter_tensors_bit_exact']=a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
 atomic(BASE/('REPLAY_AUDIT.json' if value['track']=='replay' else 'RETRAINING_AUDIT.json'),value)
 print(json.dumps(value),flush=True);return value

def main():
 assert os.environ.get('GEMMA_REPRO_TRACK')=='replay'
 from systems.b359_gemma_original_reproduction.postfit import main as postfit
 with (BASE/'REPLAY.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if (BASE/'REPLAY_AUDIT.json').exists():
   assert json.loads((BASE/'REPLAY_AUDIT.json').read_text())['passed'];return
  postfit();value=compare();assert value['passed'],'Saved original artifacts do not replay; inspect before new training'
if __name__=='__main__':main()
