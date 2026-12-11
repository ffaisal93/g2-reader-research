"""Apply the precommitted CAL rule; freeze selected solver before fresh calls."""
import hashlib,json,time
from systems.b244_supported_raw_text_editor.data import ROOT,HERE
from systems.b156_native_source_clean_policy.native import atomic

def main():
 assert not (HERE/'FROZEN.json').exists(),'Never overwrite a selected frozen solver.'
 pre=json.loads((HERE/'PRECOMMITTED_PROCEDURE.json').read_text())
 for name,digest in pre['hashes'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,('Precommitted code/data changed',name)
 report=json.loads((HERE/'RESULTS.json').read_text());parents=json.loads((ROOT/'experiments/b243_frozen_native_controller/FROZEN.json').read_text());families={}
 for f in ['q3','q35']:
  eligible=[]
  for policy in ['public','adapter']:
   v=report['families'][f]['policies'][policy]['best_quality_qualified']
   if v:eligible.append((policy,v))
  if not eligible:
   atomic(HERE/'SELECTION_DECISION.json',dict(advance=False,reason='No solver meets the precommitted three-metric CAL quality floor for both families.',failed_family=f,confirmation_of_this_solver_not_run=True));return
  policy,value=max(eligible,key=lambda item:(item[1]['counts'][0],sum(item[1]['counts']),-item[1]['edit_count'],item[0]=='public'));cfg=parents['families'][f];families[f]=dict(profile=cfg['profile'],pages=cfg['pages'],policy=policy,threshold=value['threshold'],adapter=str(HERE/'adapters'/f) if policy=='adapter' else None,calibration_percent=value['percent'])
 files=[HERE/'PRECOMMITTED_PROCEDURE.json',HERE/'RESULTS.json',HERE/'DATA_AUDIT.json',ROOT/'systems/b244_supported_raw_text_editor/data.py',ROOT/'systems/b244_supported_raw_text_editor/policy.py',ROOT/'systems/b244_supported_raw_text_editor/runtime.py']
 for f in families:
  complete=json.loads((HERE/'adapters'/f/'TRAINING_COMPLETE.json').read_text());assert complete['steps']==64
  token=json.loads((HERE/'adapters'/f/'TOKEN_AUDIT.json').read_text());assert token['records']==512 and token['truncated_examples']==0
  files.extend((HERE/'adapters'/f).glob('adapter*'))
 atomic(HERE/'FROZEN.json',dict(families=families,created_unix=time.time(),precommitted_before_B243_primary_unblinding=True,secondary_fresh_answers_not_used_for_selection=True,online_teacher=False,sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}));atomic(HERE/'SELECTION_DECISION.json',dict(advance=True,selected=families,actual_keep_stopping_cost_and_secondary_fresh_quality_not_yet_tested=True))
if __name__=='__main__':main()
