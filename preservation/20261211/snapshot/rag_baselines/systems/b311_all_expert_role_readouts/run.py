"""Readout/cascade diagnosis after the fixed all-expert source role is frozen."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
NEW=ROOT/'experiments/b309_all_expert_source_critic';BASE=ROOT/'experiments/b297_expert_readout_repair';EXTRA=ROOT/'experiments/b298_expanded_source_calibration';HERE=ROOT/'experiments/b311_all_expert_role_readouts';RANK=ROOT/'experiments/b312_all_expert_difference_ranker';POLICY=ROOT/'experiments/b313_all_expert_adequacy_exit';ARMS=['joint','text','refined','fusion']
def observations(family):
 from systems.b304_bounded_portfolio.data import observations as old
 rows=old(family)
 for r in rows:
  p=NEW/'features'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json');m=json.loads(p.read_text());fp=p.with_suffix('.npz');assert m['feature_file_sha256']==hashlib.sha256(fp.read_bytes()).hexdigest();z=np.load(fp)
  assert [m['unique_answers'][m['arm_indices'][a]] for a in ARMS]==r['answers']
  r['source_features']={f:np.array([z[f][m['arm_indices'][a]] for a in ARMS]) for f in ['adapted','frozen']}
 return rows

def main():
 for f in ['q3','q35','gemma4_e4b']:
  assert (NEW/'training'/f/'TRAINING_COMPLETE.json').exists()
  for r in read(NEW/'inputs'/(f+'.jsonl')):
   p=NEW/'features'/f/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json');m=json.loads(p.read_text());assert m['input_sha256']==hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest();assert m['feature_file_sha256']==hashlib.sha256(p.with_suffix('.npz').read_bytes()).hexdigest()
   answers=dict(r['answers'])
   if any(a not in answers for a in ARMS):
    full=json.loads((EXTRA/'records'/f/p.name).read_text());assert full['complete'] and full['input_sha256']==m['input_sha256'];answers=full['answers']
   assert [m['unique_answers'][m['arm_indices'][a]] for a in ARMS]==[answers[a] for a in ARMS]
   if m.get('candidate_answers_sha256'):assert m['candidate_answers_sha256']==hashlib.sha256(json.dumps(answers,sort_keys=True).encode()).hexdigest()
 HERE.mkdir(exist_ok=True)
 for name,target in [('inputs',BASE/'inputs'),('features',NEW/'features')]:
  if not (HERE/name).exists():(HERE/name).symlink_to(target,target_is_directory=True)
 import systems.b297_expert_readout_repair.train as train
 train.HERE=HERE;train.CRITIC=NEW
 for f in ['q3','q35','gemma4_e4b']:
  train.main(f,source_labels=ROOT/'experiments/b300_extractable_source_labels/merged_source',export_dtype=torch.float64)
  old=torch.load(ROOT/'experiments/b302_consistent_source_repair/training'/f/'frozen_source_head.pt',weights_only=True);new=torch.load(HERE/'training'/f/'frozen_source_head.pt',weights_only=True);assert all(torch.equal(old[k],new[k]) for k in old),'Frozen-base readout control changed; isolate before attribution'
 # Keep original actor/grade identity, replacing only the frozen source features.
 dest=HERE/'calibration';dest.mkdir(exist_ok=True)
 for f in ['q3','q35','gemma4_e4b']:
  folder=dest/'records'/f;folder.mkdir(parents=True,exist_ok=True)
  for r in read(EXTRA/'inputs'/(f+'.jsonl')):
   stem=hashlib.sha256(r['id'].encode()).hexdigest();op=NEW/'features'/f/(stem+'.json');m=json.loads(op.read_text());assert m['input_sha256']==hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest();answers={a:m['unique_answers'][m['arm_indices'][a]] for a in ARMS};assert all(answers[a]==text for a,text in r['answers'].items());atomic(folder/(stem+'.json'),dict(m,complete=True,answers=answers,source_feature_compatibility_view_only=True));npz=folder/(stem+'.npz')
   if not npz.exists():npz.symlink_to(op.with_suffix('.npz'))
 split=NEW/'CALIBRATION_SPLIT.json'
 if not split.exists():split.symlink_to(ROOT/'experiments/b292_trained_source_critic/CALIBRATION_SPLIT.json')
 extra={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (NEW/'training').glob('*/adapter/adapter_model.safetensors')};atomic(HERE/'ADDITIONAL_FROZEN_WEIGHTS.json',extra)
 import systems.b298_expanded_source_calibration.calibrate as cal
 cal.CRITIC=NEW
 from systems.b302_consistent_source_repair.calibrate import run
 run(HERE)
 import systems.b305_within_question_ranker.run as rank
 rank.HERE=RANK;rank.DATA=HERE;rank.observations=observations;rank.main()
 for f in ['q3','q35','gemma4_e4b']:
  old=torch.load(ROOT/'experiments/b305_within_question_ranker/training'/f/'frozen_head.pt',weights_only=True);new=torch.load(RANK/'training'/f/'frozen_head.pt',weights_only=True);assert all(torch.equal(old[k],new[k]) for k in old)
 import systems.b307_observed_adequacy_exit.run as policy
 policy.HERE=POLICY;policy.HEADS=RANK;policy.ABSOLUTE=HERE;policy.observations=observations;policy.main()
 from types import SimpleNamespace
 from systems.b314_end_to_end_source_exit.run import main as end_to_end
 end_to_end(SimpleNamespace(role_root=str(NEW),rank_root=str(RANK),absolute_root=str(HERE),feature_root=str(NEW),tag='all_expert_role'))
 from systems.b315_honest_score_correction.run import main as honest
 for family in ['q3','q35','gemma4_e4b']:honest(family)
 atomic(HERE/'COMPLETE.json',dict(all_four_expert_source_training_only=True,frozen_base_controls_bit_exact=True,old_check_is_development=True,actual_cost_not_measured=True,no_main_table_change=True))
if __name__=='__main__':main()
