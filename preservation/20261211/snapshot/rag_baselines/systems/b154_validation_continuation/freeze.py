"""Freeze only after actual calibration passes; never reads confirmation outcomes."""
import hashlib,json,time
from pathlib import Path
from systems.b154_validation_continuation.prepare import ROOT,HERE
from systems.b138_state_aware_cascade.runner import atomic

def main():
 assert not (HERE/'frozen/FINAL_FREEZE.json').exists();result=json.loads((HERE/'calibration_serving/RESULTS.json').read_text());assert result['all_models_measured_calibration_promising'],'No confirmation before measured calibration succeeds'
 assert not list((HERE/'confirmation/timing').glob('*/*.json')),'Confirmation already started'
 native=ROOT/'experiments/b146_cached_confidence_probe/native_confirmation';assert len((native/'generation.jsonl').read_text().splitlines())==200
 if not (HERE/'native_confirmation').exists():(HERE/'native_confirmation').symlink_to(native)
 (HERE/'data').mkdir(exist_ok=True)
 if not (HERE/'data/test').exists():(HERE/'data/test').symlink_to(native)
 paths=[ROOT/p for p in ['systems/b152_repair_coverage/runtime.py','systems/b151_evidence_value_policy/reader.py','systems/b151_evidence_value_policy/train.py','systems/b151_evidence_value_policy/data.py','systems/b146_cached_confidence_probe/smoke.py','systems/b139_shared_prefix_controller/run.py','systems/b138_state_aware_cascade/runner.py','systems/b138_state_aware_cascade/rollout.py','systems/b104_visdom_reader/run_visdom.py','systems/b125_b108_all_b47/run.py','systems/b136_text_only_rag/run.py','systems/b139_shared_prefix_controller/paired_audit.py','systems/b144_primary_aligned_controller/paired.py','systems/b144_primary_aligned_controller/report.py','systems/b138_state_aware_cascade/canonical.py','experiments/b83_qwen35_2b_live_router/scripts/judge.py']]+list((ROOT/'systems/b154_validation_continuation').glob('*.py'))
 models={}
 for f in ['q3','q35','gemma4_e4b']:
  p=HERE/'frozen'/f/'selected.json';paths.append(p);h=json.loads(p.read_text());models[f]=h
  if h['adapter_path']:paths.extend(x for x in Path(h['adapter_path']).iterdir() if x.is_file())
 atomic(HERE/'frozen/FINAL_FREEZE.json',{'models':models,'serving_artifact_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},'native_generation_sha256':hashlib.sha256((native/'generation.jsonl').read_bytes()).hexdigest(),'native_questions_sha256':hashlib.sha256((native/'source_questions.jsonl').read_bytes()).hexdigest() if (native/'source_questions.jsonl').exists() else None,'frozen_unix':time.time(),'native_confirmation_outcomes_used':False,'measured_calibration':result,'final_success_criterion_changed':False})
 print('Frozen all family policies before native confirmation.',flush=True)
if __name__=='__main__':main()
