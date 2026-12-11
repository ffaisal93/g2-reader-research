"""Reuse the same measured-calibration selection rule, freeze adapter artifacts too."""
import hashlib,json
from systems.b147_cached_confidence_adapter.train import HERE,OLD,ROOT
from systems.b146_cached_confidence_probe import calibration_report as shared

def main():
    shared.HERE=HERE
    shared.PREFIXES=['direct','brief','text','reference_prefix']
    shared.main()
    path=HERE/'frozen/FINAL_FREEZE.json'
    if path.exists():
        value=json.loads(path.read_text());files=[]
        for family in ['q3','q35','gemma4_e4b']:
            files+=list((HERE/'checkpoints'/family/'adapter').glob('adapter_*'))
        files+=[ROOT/p for p in ['systems/b147_cached_confidence_adapter/reader.py','systems/b147_cached_confidence_adapter/head.py','systems/b147_cached_confidence_adapter/prompt.py','systems/b146_cached_confidence_probe/reader.py','systems/b144_primary_aligned_controller/runtime.py','systems/b138_state_aware_cascade/runner.py','systems/b139_shared_prefix_controller/run.py']]
        value['serving_artifact_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        shared.atomic(path,value)
if __name__=='__main__':main()
