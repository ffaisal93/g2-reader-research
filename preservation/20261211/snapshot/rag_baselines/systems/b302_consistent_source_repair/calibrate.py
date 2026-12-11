"""Reuse the identical clean-calibration rule; no further coefficient fitting."""
import contextlib,hashlib,json,time
from pathlib import Path
from systems.b156_native_source_clean_policy.native import ROOT

def run(headroot):
 import systems.b298_expanded_source_calibration.calibrate as cal
 base=ROOT/'experiments/b298_expanded_source_calibration';dest=headroot/'calibration';dest.mkdir(parents=True,exist_ok=True)
 for name in ['inputs','records','teacher','CLEAN_INCLUDED_METADATA.jsonl']:
  p=dest/name
  if not p.exists():p.symlink_to(base/name,target_is_directory=(base/name).is_dir())
 parent=json.loads((base/'FROZEN.json').read_text());weights=dict(parent['weight_files'])
 additional=headroot/'ADDITIONAL_FROZEN_WEIGHTS.json'
 if additional.exists():weights.update(json.loads(additional.read_text()))
 for p in (headroot/'training').glob('*/*_head.pt'):weights[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
 (dest/'FROZEN.json').write_text(json.dumps(dict(unix=time.time(),weight_files=weights,no_further_weight_fitting_on_calibration=True,rule='Same6 source readout/reduction alternatives, equal Avg3 then strict then fixed-name tie break; original64 SELECT plus70 clean public train/dev questions. Existing64 CHECK is diagnosis only.'),indent=2));cal.HERE=dest;cal.HEADS=headroot
 with (dest/'calibration.log').open('w') as log,contextlib.redirect_stdout(log):cal.main()
 result=json.loads((dest/'RESULTS.json').read_text());print(json.dumps({f:dict(chosen=r['chosen'],calibration=r['subsets']['calibration']['selected'],check=r['subsets']['old_check']['selected'],check_floor=r['subsets']['old_check']['meets_every_fixed_metric']) for f,r in result['models'].items()}),flush=True)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);run(Path(p.parse_args().root))
