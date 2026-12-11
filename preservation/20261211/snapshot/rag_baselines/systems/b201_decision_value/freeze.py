"""Freeze a development-selected procedure before any new-test QA is generated."""
import hashlib,json,time
import numpy as np
from pathlib import Path
from systems.b201_decision_value.train import HERE,ROOT
from systems.b156_native_source_clean_policy.native import atomic

def main():
    result=json.loads((HERE/'RESULTS.json').read_text());heads={}
    for family,item in result['families'].items():
        backend=item['selected_profile'];r=item['profiles'][backend];path=HERE/family/backend/'head.joblib'
        config=dict(family=family,backend=backend,kind=r['selected_model']['kind'],threshold=r['threshold'],value_path=str(path),
            value_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),full_profile=('fusion' if family=='q3' else 'full') if backend=='legacy' else 'reuse',
            online_teacher=False,empty_joint_always_continues=True,empty_full_never_replaces_joint=True)
        dest=HERE/'calibrated'/family/'selected.json';atomic(dest,config);heads[family]=hashlib.sha256(dest.read_bytes()).hexdigest()
        with np.load(HERE/family/backend/'CAL.npz') as data:
            for uid,score,use in zip(data['ids'],data['scores'],data['use']):
                atomic(HERE/'calibration'/family/(hashlib.sha256(str(uid).encode()).hexdigest()+'.json'),dict(id=str(uid),value=float(score),continue_full=bool(use)))
    files=[ROOT/'systems'/name for name in ['b201_decision_value/train.py','b201_decision_value/runtime.py','b201_decision_value/serve.py','b191_joint_first_value/runtime.py','b191_joint_first_value/collect.py','b194_joint_reuse_value/runtime.py','b190_budget512_confirmation/runtime.py']]
    atomic(HERE/'frozen/FINAL_FREEZE.json',dict(frozen_unix=time.time(),head_sha256=heads,code_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        confirmation_generation_started=False,new_test_source='b197_fresh_native_reserve',prior_native_test_already_unblinded=True,
        new_test_never_used_for_training_or_selection=True,development_selected_general_algorithm=True,selection='FIT group-CV routing utility, then CAL metrics/cost constrained threshold and profile.'))

if __name__=='__main__':main()
