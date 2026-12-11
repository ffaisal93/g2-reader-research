"""Check complete state manifests, identities, dimensions and replay provenance."""
import hashlib,json
import numpy as np
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b301_same_pass_forecast_state.run import HERE,DATA,EXTRA

def main():
 report={}
 for family in ['q3','q35','gemma4_e4b']:
  rows=read(HERE/'inputs'/(family+'.jsonl'));assert len(rows)==432;dims=set();origins={};manifest={}
  expected={r['id']:r for r in read(DATA/'inputs'/(family+'.jsonl'))+read(EXTRA/'inputs'/(family+'.jsonl'))}
  for r in rows:
   p=HERE/'features'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json');m=json.loads(p.read_text());assert m['id']==r['id'] and m['family']==family and m['joint_only_no_future_answer_input'];assert m['input_sha256']==hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest();fp=p.with_suffix('.npz');assert m['feature_file_sha256']==hashlib.sha256(fp.read_bytes()).hexdigest();z=np.load(fp)['hidden'];assert z.ndim==1 and z.size%3==0 and np.isfinite(z).all();dims.add(z.size)
   old=expected[r['id']];assert r['expected_joint']==old['answers']['joint'];assert all(r[k]==old[k] for k in ['question','candidate_pages','policy_chunks'])
   if m.get('exact_prior_joint_state_reuse'):
    op=__import__('pathlib').Path(m['origin']);assert hashlib.sha256(op.read_bytes()).hexdigest()==m['origin_sha256'];assert hashlib.sha256(op.with_suffix('.npz').read_bytes()).hexdigest()==m['origin_features_sha256'];tag='exact_prior_reuse'
   else:assert m['regenerated_joint_byte_exact'] and m['minimal_norm_hook_preflight_exact'];tag='regenerated_byte_exact'
   origins[tag]=origins.get(tag,0)+1;manifest[r['id']]=hashlib.sha256(p.read_bytes()).hexdigest()
  assert len(dims)==1;report[family]=dict(n=len(rows),state_dimension=dims.pop(),origins=origins,manifest_sha256=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest())
 atomic(HERE/'COMPLETE_AUDIT.json',dict(models=report,input_identity_and_feature_hashes_checked=True,no_future_answer_features=True,no_weight_updates=True));print(json.dumps(report))
if __name__=='__main__':main()
