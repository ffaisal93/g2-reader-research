from systems.b357_original_matched.common import *

def main():
 BASE.mkdir(exist_ok=True)
 for f in ['q35_4b','q3vl_32b']:
  for n in ['critic','policy','bank','locks','source_teacher','teacher/primary','data','features','policy_features','frozen','training','smoke','benchmark','timing','warm','technical']:
   (BASE/f/n).mkdir(parents=True,exist_ok=True)
  for n in ['training','full','smoke','timing','partial','qa_locks']:(BASE/f/n/f).mkdir(parents=True,exist_ok=True)
 old=ROOT/'experiments/b309_all_expert_source_critic'
 canonical=read(old/'inputs/gemma4_e4b.jsonl')
 # The answers are model-specific. Preserve every original non-answer field.
 inputs=[{k:v for k,v in r.items() if k!='answers'} for r in canonical]
 assert len(inputs)==432
 for f in ['q3','q35']:
  other=read(old/'inputs'/(f+'.jsonl'))
  assert [{k:v for k,v in r.items() if k!='answers'} for r in other]==inputs
 (BASE/'CRITIC_INPUTS.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in inputs))
 source=ROOT/'experiments/b324_clean_global_options'
 (BASE/'POLICY_INPUTS.jsonl').write_bytes((source/'INPUTS.jsonl').read_bytes())
 (BASE/'PROMPTS.json').write_bytes((source/'PROMPTS.json').read_bytes())
 cal=json.loads((ROOT/'experiments/b354_gemma_original_plus_visual/ORIGINAL_CALIBRATION.json').read_text())
 calids=cal['ids'];assert len(calids)==134
 fit=[r['id'] for r in inputs if r.get('split')=='fit'];assert len(fit)==234 and not set(fit)&set(calids)
 calsplits={r['id']:'fit' if r['id'] in fit else ('cal' if r['id'] in calids else 'check') for r in inputs}
 calsplits.update({r['id']:r['split'] for r in policy_rows()})
 # This is an identity/stratum file, never a source of targets.
 atomic(BASE/'SPLITS.json',dict(fit=fit,cal=calids,check=[r['id'] for r in inputs if r['id'] not in set(fit+calids)]))
 gold={}
 for n in ['b286_representative_training_actors','b298_expanded_source_calibration','b324_clean_global_options']:
  for r in read(ROOT/'experiments'/n/'DIAGNOSTIC.jsonl'):gold[r['question_id']]=r
 assert all(r['id'] in gold for r in inputs)
 (BASE/'PUBLIC_GOLD.jsonl').write_text(''.join(json.dumps(gold[r['id']])+'\n' for r in inputs))
 (BASE/'INPUTS.jsonl').write_bytes((ROOT/'experiments/b339_complete_model_suite/INPUTS.jsonl').read_bytes())
 (BASE/'GOLD.jsonl').write_bytes((ROOT/'experiments/b349_updated_refine_suite/GOLD.jsonl').read_bytes())
 (BASE/'TIMING_INPUTS.jsonl').write_bytes((ROOT/'experiments/b349_updated_refine_suite/TIMING_INPUTS.jsonl').read_bytes())
 smoke=read(ROOT/'experiments/b339_complete_model_suite/SMOKE_INPUTS.jsonl')
 (BASE/'SMOKE_INPUTS.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in smoke))
 original_files=['systems/b309_all_expert_source_critic/train.py','systems/b311_all_expert_role_readouts/run.py',
  'systems/b305_within_question_ranker/run.py','systems/b307_observed_adequacy_exit/run.py',
  'systems/b327_full_information_policy/run.py','systems/b324_clean_global_options/run.py',
  'systems/b296_actual_expert_training/source_audit.py','systems/b300_extractable_source_labels/run.py','systems/b300_extractable_source_labels/merge.py']
 atomic(BASE/'MATCH_AUDIT.json',dict(passed=True,original_three_model_nonanswer_inputs_identical=True,
  critic_input_fields_preserved=True,critic_contexts=432,eligible_fit=234,cal=134,
  policy_input_bytes_preserved=sha(BASE/'POLICY_INPUTS.jsonl')==sha(source/'INPUTS.jsonl'),
  original_sources={p:sha(ROOT/p) for p in original_files},policy_prompts_sha256=sha(BASE/'PROMPTS.json'),
  corpus_sha256={s:sha(source/'corpus'/s/'all/chunks.jsonl') for s in ['fit','cal']},
  retrieval='Original supplied checker inputs plus original B324 BM25@5 policy inputs and BM25 Search retrieval; no BGE development re-retrieval',
  costs='Original Reader CUDA-event generation_gpu_seconds; no HTTP wall-time proxy',
  training='Original four J/T/R/F arms; seed292;4 epochs; global batch8 with8 data-parallel ranks; r8 alpha16; original AdamW/loss/shuffle',
  readout='Original C1 scalar-RMS quality LR and alpha1 zero-intercept difference ranker; normalization counts all eligible FIT contexts',
  calibration='Original B312 all-four feature selection, B313 quality/token threshold selection and B327 five-route utility/CV/gates',
  five_routes=['keep','visual_expert','fusion','dr_v','dr_vt'],no_legacy_adaptive_floor=True,
  necessary_hardware_change='32B is vertically sharded over4 GPUs per training replica;8 replicas preserve original global batch and ordering. No gradient accumulation, optimizer or loss change.',
  unknown_labels='Original B296/B300 validation/repair only; never fabricate labels or force source unknowns to negatives',
  expected_differences=['generator architecture and own generated answers/labels','necessary32B model placement; no bitwise cross-model output claim'],
  no_benchmark_outcomes_used_for_fitting=True,unix=time.time()))
 atomic(BASE/'STATE.json',dict(phase='prepared',submissions=[],unix=time.time())) if not (BASE/'STATE.json').exists() else None
 print('Original critic432 and policy368 source inputs matched; audit saved',flush=True)
if __name__=='__main__':main()
