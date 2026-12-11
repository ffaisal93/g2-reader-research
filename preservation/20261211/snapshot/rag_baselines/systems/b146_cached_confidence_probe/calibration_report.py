"""Select the gate placement from actual calibration cost, before new confirmation."""
import hashlib,json,time
import joblib,numpy as np
from systems.b139_shared_prefix_controller.run import ROOT,atomic
from systems.b138_state_aware_cascade.canonical import key
HERE=ROOT/'experiments/b146_cached_confidence_probe';KEYS=['correct','factually_correct','complete'];FAMILIES=['q3','q35','gemma4_e4b'];PREFIXES=['direct','text','reference_prefix']
def main():
    assert not (HERE/'frozen/FINAL_FREEZE.json').exists(),'Already finalized'
    rows=[r for r in map(json.loads,(ROOT/'experiments/b143_clean_adaptive_controller/CLEAN_GENERATION.jsonl').read_text().splitlines()) if r['cascade_split']=='calibration'];rows=sorted(rows,key=lambda r:hashlib.sha256(('b146-native-serving-v1'+r['id']).encode()).hexdigest())[:24];out={};heads={}
    for family in FAMILIES:
        records=[json.loads((HERE/'calibration_serving/timing'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text()) for r in rows];bg=np.mean([v['always_reference']['gpu_seconds'] for v in records]);bl=np.mean([v['always_reference']['response_seconds'] for v in records]);points=[]
        for prefix in PREFIXES:
            mode='adaptive_'+prefix;unverified=[];unsafe=[];changed_reject=[];exits=0
            for v in records:
                a=v[mode];b=v['always_reference']
                if a['exit_stage']=='full':
                    if a['answer'].strip()!=b['answer'].strip():changed_reject.append(v['id'])
                    continue
                exits+=1;uid=key(v['id'],a['answer']);path=HERE/'primary/judgments'/('anonymous__'+uid+'.json')
                if not path.exists():path=HERE/'extra_primary/judgments'/path.name
                if not path.exists():unverified.append(v['id'])
                elif not all(json.loads(path.read_text())['judge'][k] for k in KEYS):unsafe.append(v['id'])
            g=float(np.mean([v[mode]['gpu_seconds'] for v in records]));l=float(np.mean([v[mode]['response_seconds'] for v in records]));saving=100*(1-g/bg);latency=100*(1-l/bl);verified=not(unverified or unsafe or changed_reject);feasible=bool(verified and saving>=5 and latency>0);points.append({'prefix':prefix,'questions':len(rows),'exits':exits,'mean_gpu_seconds':g,'mean_returned_response_seconds':l,'reference_mean_gpu_seconds':float(bg),'reference_mean_returned_response_seconds':float(bl),'gpu_saving_percent':float(saving),'response_saving_percent':float(latency),'ungraded_accepted_ids':unverified,'non_fully_correct_accepted_ids':unsafe,'different_rejected_full_answer_ids':changed_reject,'calibration_quality_verified_by_intrinsic_max_scores_and_exact_rejection_answers':verified,'feasible':feasible})
        choices=[v for v in points if v['feasible']];chosen=min(choices,key=lambda v:(v['mean_gpu_seconds'],v['mean_returned_response_seconds'],v['prefix'])) if choices else None;out[family]={'candidates':points,'chosen':chosen}
        if chosen:
            head=joblib.load(HERE/'frozen'/family/(chosen['prefix']+'.joblib'));head['enabled']=True;head['measured_calibration_selection']=chosen;heads[family]=head
    atomic(HERE/'calibration_serving/RESULTS.json',{'models':out,'all_models_have_feasible_policy':len(heads)==3,'new_confirmation_outputs_used':False,'selection_rule':'minimum measured GPU-service time subject to >=5% GPU savings, positive latency savings and verified zero-harm calibration exits; identical rule for all families','sample':'24 hash-selected questions from the existing86 calibration split, no new evaluation questions','not_population_guarantee':True});print(json.dumps(out,indent=2),flush=True)
    if len(heads)==3:
        for f,h in heads.items():joblib.dump(h,HERE/'frozen'/f/'deployment.joblib')
        atomic(HERE/'frozen/FINAL_FREEZE.json',{'models':{f:{'prefix':h['prefix'],'profile':h['profile'],'deployment_head_sha256':hashlib.sha256((HERE/'frozen'/f/'deployment.joblib').read_bytes()).hexdigest()} for f,h in heads.items()},'policy_selection_used_only_existing_fit_and_calibration_data':True,'native_confirmation_generation_sha256':hashlib.sha256((HERE/'native_confirmation/generation.jsonl').read_bytes()).hexdigest(),'frozen_unix':time.time(),'runtime_code_sha256':hashlib.sha256((ROOT/'systems/b146_cached_confidence_probe/runtime.py').read_bytes()).hexdigest()})
if __name__=='__main__':main()
