from systems.b345_candidate_checker_retraining.common import *
import collections,time

def main():
 if (HERE/'MANIFEST.json').exists():return
 rows=read(BASE/'INPUTS.jsonl');assert collections.Counter(r['split'] for r in rows)==dict(fit=234,cal=134)
 (HERE/'DEVELOPMENT_INPUTS.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
 old=set(r['id'] for r in read(PILOT/'INPUTS.jsonl'));bench=read(ROOT/'experiments/b339_complete_model_suite/INPUTS.jsonl');selected=[]
 for i,d in enumerate(sorted({r['dataset'] for r in bench})):
  pool=[r for r in bench if r['dataset']==d and r['id'] not in old];pool.sort(key=lambda r:hashlib.sha256(('345-second-panel:'+r['id']).encode()).hexdigest());selected+=pool[:12 if i==4 else 13]
 assert len(selected)==64 and not old&{r['id'] for r in selected}
 (HERE/'INPUTS.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected))
 gold=read(BASE/'DIAGNOSTIC.jsonl');(HERE/'DEVELOPMENT_GOLD.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in gold))
 bg={r['question_id']:r for r in read(ROOT/'experiments/b322_scope_fullbenchmark/DIAGNOSTIC.jsonl')};(HERE/'GOLD.jsonl').write_text(''.join(json.dumps(bg[r['id']])+'\n' for r in selected))
 for name in ['tasks','source_teacher','data','training','features','frozen','variant_runs','teacher/primary']:(HERE/name).mkdir(parents=True,exist_ok=True)
 for key in MODELS:
  for name in ['training','features']:(HERE/name/key).mkdir(parents=True,exist_ok=True)
  folder=HERE/'variant_runs'/variant(key)
  for name in ['banks','full','locks']:(folder/name/base_family(key)).mkdir(parents=True,exist_ok=True)
  (folder/'INPUTS.jsonl').write_text((HERE/'INPUTS.jsonl').read_text())
 # Source groups and benchmark exclusions retain the original public-data audit.
 audit=ROOT/'experiments/b322_scope_fullbenchmark/next_sourceview_preparation/PREPARATION.json';a=json.loads(audit.read_text());assert not a['fit_CAL_source_overlap'] and not a['benchmark_source_overlap']
 for f in BASE_MODELS:
  for r in rows:assert actor(r,f)['complete']
 atomic(HERE/'MANIFEST.json',dict(models=MODELS,variants=VARIANTS,fit=234,calibration_questions=134,diagnostic_questions=64,
  first_pilot_questions_excluded=True,question_ids_chosen_before_retrained_outcomes=True,question_level_holdout_not_claimed_document_disjoint=True,
  development_candidate_bank=str(BASE),no_new_generation_needed_for_development=True,
  original_development_inputs_sha256=sha(BASE/'INPUTS.jsonl'),benchmark_input_sha256=sha(HERE/'INPUTS.jsonl'),
  source_audit_sha256=sha(audit),source_teacher='Same local Qwen3.5-27B source-aware rubric, valid agreement in two candidate orders; at most four candidates/request.',
  training='Separate verification-only LoRA r8 alpha16, four epochs, effective batch8, lr5e-5/head1e-3; added scoring layers. Original generator frozen.',
  quality_readout='FIT source-supervised logistic C1, fixed scalar RMS normalization',rank_readout='FIT within-question source-quality differences, Ridge alpha1',
  calibration='CAL only: select adapted/frozen feature and threshold by Avg3, then strict correctness, then lower generation-work proxy; all rules fixed across variants.',
  training_arm_counts_differ_by_available_candidates=True,auxiliary_fusion_or_visual_expert_answers_declared_in_each_variant=True,
  visual_only_checker_uses_images_only=True,other_checkers_use_both_modalities=True,
  main_comparators=['original frozen J+T Check-and-Refine','matched retrained J+T checker'],
  benchmark_references_only_for_offline_grading=True,full_2271_new_ablation_not_authorized_by_this_pilot=True,
  stage_reuse_means_no_measured_fresh_online_latency=True,global_gpu_cap=25,unix=time.time()))
 atomic(HERE/'STATE.json',dict(phase='source_annotation',submissions=[],unix=time.time()))
 print('Prepared 12 checker fits and a separate 64-question panel.')
if __name__=='__main__':main()
