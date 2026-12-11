"""One fixed development-only choice rule for both backbones; never reads test grades."""
import hashlib,json,time
from pathlib import Path
from systems.b156_native_source_clean_policy.native import atomic
from systems.b178_solver_prefill_value.data import ROOT,KEYS
HERE=ROOT/'experiments/b189_development_policy_selection'
INPUTS={
 'q3':('b178_solver_prefill_value','b188_q3_single_call_calibration'),
 'q35':('b186_marginal_metric_value','b187_single_call_calibration')}

def select():
    results={}
    for family,(controller,cheap) in INPUTS.items():
        measured=json.loads((ROOT/'experiments'/controller/'MEASURED_CALIBRATION_REPORT.json').read_text());cheap=json.loads((ROOT/'experiments'/cheap/'RESULTS.json').read_text())
        base=measured['methods']['always_reference'];reference=base['primary_percent'];candidates=[]
        for mode,v in measured['methods'].items():
            if v['primary_percent'] is not None:candidates.append(dict(name=controller+':'+mode,quality=v['primary_percent'],gpu_seconds=v['mean_gpu_seconds'],cost_kind='matched_full_execution'))
        for mode,v in cheap['methods'].items():
            candidates.append(dict(name=mode,quality=v['primary_percent'],gpu_seconds=v['mean_gpu_seconds'],cost_kind='single_call_measurement; online_retrieval_CPU_not_in_GPU_metric'))
        for c in candidates:
            c['delta_pp']={k:c['quality'][k]-reference[k] for k in KEYS};c['quality_feasible']=all(v>=-1. for v in c['delta_pp'].values())
        eligible=[c for c in candidates if c['quality_feasible']];assert eligible
        best=min(eligible,key=lambda c:(c['gpu_seconds'],-sum(c['quality'].values())/3,c['name']))
        results[family]=dict(reference_primary_percent=reference,selected=best,candidates=candidates,selection_used_only_development=True)
    atomic(HERE/'DEVELOPMENT_SELECTION.json',dict(models=results,quality_margin_pp=1.,rule='Cheapest measured generation cost among candidates satisfying all three development quality constraints; identical rule for both backbones.',confirmation_outcomes_read=False,confirmation_verification_still_required=True,verified_success=False))

def main():
    paths=[ROOT/'experiments'/controller/'MEASURED_CALIBRATION_REPORT.json' for controller,_ in INPUTS.values()]+[ROOT/'experiments'/cheap/'RESULTS.json' for _,cheap in INPUTS.values()]
    while not all(p.exists() for p in paths):time.sleep(25)
    select()
if __name__=='__main__':main()
